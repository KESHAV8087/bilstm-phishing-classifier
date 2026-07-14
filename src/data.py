"""Data loading, cleaning, tokenization, and split for the phishing URL classifier.

Key design decisions (all documented in the README):
- Deduplicate URLs before splitting to prevent train/test leakage
- Stratified subsample to a manageable size
- Stratified 70/15/15 train/val/test split with explicit leakage check
- Build vocabulary from training set only (no leakage from val/test)
- Character-level tokenization with <PAD>=0 and <UNK>=1 special tokens
"""

import json
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader


# Special tokens - reserved indices in the vocabulary
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

# Default configuration
DEFAULT_MAX_LEN = 200
DEFAULT_SUBSAMPLE_SIZE = 50_000
DEFAULT_RANDOM_STATE = 42


def load_and_clean(data_path: str | Path) -> pd.DataFrame:
    """Load the Kaggle phishing URL dataset and clean it.

    Args:
        data_path: Path to phishing_site_urls.xlsx (or .csv).

    Returns:
        DataFrame with columns 'URL' and 'label'. Nulls dropped, exact
        duplicates removed. Note: 42,000 duplicate URLs (~8% of data) are
        removed here to prevent train/test leakage downstream.
    """
    path = Path(data_path)
    if path.suffix == ".xlsx":
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    # Drop nulls
    df = df.dropna(subset=["URL"]).reset_index(drop=True)

    # Drop exact-duplicate URLs. Without this, the same URL can appear in both
    # train and test after splitting, silently inflating accuracy.
    df = df.drop_duplicates(subset=["URL"]).reset_index(drop=True)

    # Clean stray whitespace and control characters seen in the raw data
    df["URL"] = df["URL"].str.replace(r"[\t\n\r]", "", regex=True).str.strip()

    return df


def stratified_subsample(
    df: pd.DataFrame,
    n: int = DEFAULT_SUBSAMPLE_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Take a stratified random subsample of size n, preserving class proportions.

    Subsampling exists purely for compute reasons - training on the full 549K
    URLs is unnecessary at the model scale used here.
    """
    df_sample, _ = train_test_split(
        df,
        train_size=n,
        stratify=df["label"],
        random_state=random_state,
    )
    return df_sample.reset_index(drop=True)


def make_splits(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into stratified train/val/test with explicit leakage verification.

    Returns (train_df, val_df, test_df). The test fraction is 1 - train_frac - val_frac.
    Raises AssertionError if any URL appears in more than one split.
    """
    test_frac = 1.0 - train_frac - val_frac
    assert 0 < test_frac < 1, f"Invalid split fractions: {train_frac}, {val_frac}"

    # Map labels: bad=1 (phishing = positive class), good=0 (legitimate)
    df = df.copy()
    if df["label"].dtype == object:
        df["y"] = (df["label"] == "bad").astype(int)
    else:
        df["y"] = df["label"].astype(int)

    # First split: train_frac vs the remaining (val + test)
    train_df, temp_df = train_test_split(
        df,
        train_size=train_frac,
        stratify=df["y"],
        random_state=random_state,
    )
    # Second split: divide the remainder into val and test
    val_size_in_temp = val_frac / (val_frac + test_frac)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_size_in_temp,
        stratify=temp_df["y"],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Explicit leakage check - no URL should appear in more than one split
    train_urls = set(train_df["URL"])
    val_urls = set(val_df["URL"])
    test_urls = set(test_df["URL"])
    assert len(train_urls & val_urls) == 0, "Leakage: URLs in both train and val"
    assert len(train_urls & test_urls) == 0, "Leakage: URLs in both train and test"
    assert len(val_urls & test_urls) == 0, "Leakage: URLs in both val and test"

    return train_df, val_df, test_df


def build_vocab(train_urls: list[str] | pd.Series) -> dict[str, int]:
    """Build character vocabulary from the training set only.

    Reserves index 0 for <PAD>, 1 for <UNK>. All other characters get
    sequential indices starting at 2.

    Building the vocab from training only (not the full dataset) prevents
    a subtle form of leakage - the model shouldn't "know about" characters
    that only appear in val/test.
    """
    char_counts = Counter()
    for url in train_urls:
        char_counts.update(url)

    vocab: dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for ch, _ in char_counts.most_common():
        vocab[ch] = len(vocab)
    return vocab


def encode_url(url: str, vocab: dict[str, int], max_len: int = DEFAULT_MAX_LEN) -> list[int]:
    """Convert a URL string to a fixed-length list of token IDs.

    Truncates to max_len characters. Pads with PAD_IDX if shorter.
    Unknown characters map to UNK_IDX.
    """
    ids = [vocab.get(ch, UNK_IDX) for ch in url[:max_len]]
    ids = ids + [PAD_IDX] * (max_len - len(ids))
    return ids


class URLDataset(Dataset):
    """PyTorch Dataset wrapping encoded URL tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def encode_split(
    urls: list[str] | pd.Series,
    labels: np.ndarray,
    vocab: dict[str, int],
    max_len: int = DEFAULT_MAX_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a full split (train/val/test) into tensor-ready numpy arrays."""
    X = np.array([encode_url(u, vocab, max_len) for u in urls], dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    return X, y


def make_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 128,
    shuffle: bool = False,
    num_workers: int = 2,
) -> DataLoader:
    """Wrap encoded arrays in a DataLoader."""
    dataset = URLDataset(X, y)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def save_vocab(vocab: dict[str, int], path: str | Path) -> None:
    """Persist vocabulary to JSON."""
    with open(path, "w") as f:
        json.dump(vocab, f)


def load_vocab(path: str | Path) -> dict[str, int]:
    """Load vocabulary from JSON."""
    with open(path) as f:
        return json.load(f)
