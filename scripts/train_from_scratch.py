"""End-to-end training script: reproduces the reported Bi-LSTM phishing results.

Runs the full pipeline:
    1. Load and clean the dataset
    2. Stratified subsample to 50K URLs
    3. Stratified 70/15/15 split with leakage check
    4. Build character vocabulary from training set only
    5. Encode all splits
    6. Train the Bi-LSTM with early stopping
    7. Evaluate on the held-out test set
    8. Save model, vocab, config, and plots

Usage:
    python scripts/train_from_scratch.py [--data-path data/phishing_site_urls.xlsx]

Training time:
    ~1 minute on a Colab T4 GPU
    ~15-20 minutes on CPU
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

# Make src importable when running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (
    DEFAULT_MAX_LEN,
    DEFAULT_SUBSAMPLE_SIZE,
    DEFAULT_RANDOM_STATE,
    build_vocab,
    encode_split,
    load_and_clean,
    make_dataloader,
    make_splits,
    save_vocab,
    stratified_subsample,
)
from src.model import BiLSTMPhishingClassifier
from src.train import evaluate, train


def set_all_seeds(seed: int) -> None:
    """Set seeds for reproducibility. Not fully deterministic on GPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Bi-LSTM phishing classifier from scratch.")
    p.add_argument("--data-path", default="data/phishing_site_urls.xlsx",
                   help="Path to the dataset file.")
    p.add_argument("--artifacts-dir", default="artifacts",
                   help="Where to save model, vocab, config.")
    p.add_argument("--results-dir", default="results",
                   help="Where to save plots.")
    p.add_argument("--subsample", type=int, default=DEFAULT_SUBSAMPLE_SIZE,
                   help="Stratified subsample size.")
    p.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN,
                   help="Max sequence length.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--max-epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_all_seeds(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    artifacts_dir = Path(args.artifacts_dir); artifacts_dir.mkdir(exist_ok=True, parents=True)
    results_dir = Path(args.results_dir); results_dir.mkdir(exist_ok=True, parents=True)

    # ---------- Data ----------
    print("\nLoading and cleaning data...")
    df = load_and_clean(args.data_path)
    print(f"After dedup: {len(df):,} URLs")

    df = stratified_subsample(df, n=args.subsample, random_state=args.seed)
    print(f"After subsampling to {args.subsample}: {df['label'].value_counts().to_dict()}")

    train_df, val_df, test_df = make_splits(df, random_state=args.seed)
    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # ---------- Tokenization ----------
    print("\nBuilding vocabulary from training set...")
    vocab = build_vocab(train_df["URL"])
    print(f"Vocab size: {len(vocab)}")

    X_train, y_train = encode_split(train_df["URL"], train_df["y"].values, vocab, args.max_len)
    X_val, y_val = encode_split(val_df["URL"], val_df["y"].values, vocab, args.max_len)
    X_test, y_test = encode_split(test_df["URL"], test_df["y"].values, vocab, args.max_len)

    train_loader = make_dataloader(X_train, y_train, batch_size=args.batch_size, shuffle=True)
    val_loader = make_dataloader(X_val, y_val, batch_size=args.batch_size, shuffle=False)
    test_loader = make_dataloader(X_test, y_test, batch_size=args.batch_size, shuffle=False)

    # ---------- Model ----------
    print("\nBuilding model...")
    model = BiLSTMPhishingClassifier(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=1,
        dropout=args.dropout,
    ).to(device)
    print(f"Parameters: {model.count_parameters():,}")

    # ---------- Training ----------
    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    print(f"\nClass balance in train: pos={n_pos}, neg={n_neg}, pos_weight={n_neg/n_pos:.3f}")

    model, history = train(
        model,
        train_loader,
        val_loader,
        device,
        n_pos=n_pos,
        n_neg=n_neg,
        max_epochs=args.max_epochs,
        patience=args.patience,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # ---------- Test evaluation ----------
    import torch.nn as nn
    pos_weight = torch.tensor([n_neg / n_pos], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)
    test_metrics, test_probs, test_labels = evaluate(model, test_loader, criterion, device)
    for k, v in test_metrics.items():
        print(f"  {k:>10}: {v:.4f}")

    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    preds = (test_probs >= 0.5).astype(int)
    cm = confusion_matrix(test_labels, preds)
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # ---------- Save artifacts ----------
    print(f"\nSaving artifacts to {artifacts_dir}/ ...")
    torch.save(model.state_dict(), artifacts_dir / "bilstm_phishing_model.pt")
    save_vocab(vocab, artifacts_dir / "vocab.json")

    config = {
        "model_type": "Character-level Bi-LSTM",
        "vocab_size": len(vocab),
        "embed_dim": args.embed_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": 1,
        "dropout": args.dropout,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "optimizer": f"Adam (lr={args.lr}, weight_decay={args.weight_decay})",
        "loss": "BCEWithLogitsLoss with pos_weight",
        "pos_weight": n_neg / n_pos,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "seed": args.seed,
    }
    with open(artifacts_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ---------- Plots ----------
    print(f"\nSaving plots to {results_dir}/ ...")
    _save_plots(history, test_labels, test_probs, results_dir)

    print("\nDone.")


def _save_plots(history: list[dict], test_labels: np.ndarray, test_probs: np.ndarray,
                results_dir: Path) -> None:
    """Save the standard 4-panel training/evaluation figure."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    epochs = [h["epoch"] for h in history]

    axes[0, 0].plot(epochs, [h["train_loss"] for h in history], "o-", label="Train Loss")
    axes[0, 0].plot(epochs, [h["val_loss"] for h in history], "s-", label="Val Loss")
    axes[0, 0].set_xlabel("Epoch"); axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Loss Curves"); axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(epochs, [h["val_acc"] for h in history], "o-", label="Val Accuracy")
    axes[0, 1].plot(epochs, [h["val_f1"] for h in history], "s-", label="Val F1")
    axes[0, 1].plot(epochs, [h["val_auc"] for h in history], "^-", label="Val ROC-AUC")
    axes[0, 1].set_xlabel("Epoch"); axes[0, 1].set_ylabel("Score")
    axes[0, 1].set_title("Validation Metrics"); axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3); axes[0, 1].set_ylim([0.7, 1.0])

    fpr, tpr, _ = roc_curve(test_labels, test_probs)
    from sklearn.metrics import roc_auc_score
    axes[1, 0].plot(fpr, tpr, label=f"ROC (AUC = {roc_auc_score(test_labels, test_probs):.4f})")
    axes[1, 0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    axes[1, 0].set_xlabel("False Positive Rate"); axes[1, 0].set_ylabel("True Positive Rate")
    axes[1, 0].set_title("ROC Curve - Test Set"); axes[1, 0].legend(); axes[1, 0].grid(alpha=0.3)

    prec, rec, _ = precision_recall_curve(test_labels, test_probs)
    axes[1, 1].plot(rec, prec, label="PR curve")
    axes[1, 1].axhline(y=test_labels.mean(), color="k", linestyle="--", alpha=0.4,
                       label=f"Baseline ({test_labels.mean():.3f})")
    axes[1, 1].set_xlabel("Recall"); axes[1, 1].set_ylabel("Precision")
    axes[1, 1].set_title("Precision-Recall - Test Set"); axes[1, 1].legend(); axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(results_dir / "bilstm_results.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
