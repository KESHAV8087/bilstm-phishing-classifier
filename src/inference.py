"""Inference: load the trained model and predict on new URLs.

Can be used as a module (import predict_url) or as a CLI:

    python -m src.inference --url "paypa1-secure-login.tk/verify"
    python -m src.inference --url "https://github.com/pytorch/pytorch"

Note on preprocessing: the model was trained on bare URLs without the
'https://' or 'http://' scheme prefix. To match training-time preprocessing,
the CLI automatically strips these prefixes before scoring. See the
README section 'Known Failure Mode' for context.
"""

import argparse
import json
from pathlib import Path

import torch

from src.data import UNK_IDX, PAD_IDX, DEFAULT_MAX_LEN, load_vocab
from src.model import BiLSTMPhishingClassifier, build_model_from_config


def load_model(
    model_path: str | Path = "artifacts/bilstm_phishing_model.pt",
    config_path: str | Path = "artifacts/config.json",
    device: torch.device | None = None,
) -> tuple[BiLSTMPhishingClassifier, dict, torch.device]:
    """Load the trained model, its config, and set up the device."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(config_path) as f:
        config = json.load(f)

    model = build_model_from_config(config)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model, config, device


def preprocess_url(url: str, strip_scheme: bool = True) -> str:
    """Match training-time preprocessing.

    Strips leading 'https://' and 'http://' by default because the training
    data contained almost no scheme-prefixed URLs (only 0.03%). See README.
    """
    url = url.replace("\t", "").replace("\n", "").replace("\r", "").strip()
    if strip_scheme:
        for prefix in ("https://", "http://"):
            if url.startswith(prefix):
                url = url[len(prefix):]
                break
    return url


def predict_url(
    url: str,
    model: BiLSTMPhishingClassifier,
    vocab: dict[str, int],
    device: torch.device,
    max_len: int = DEFAULT_MAX_LEN,
    threshold: float = 0.5,
    strip_scheme: bool = True,
) -> dict:
    """Score a single URL for phishing risk.

    Returns a dict with:
        url: The (possibly truncated) input URL.
        phishing_probability: float in [0, 1].
        prediction: 'PHISHING' or 'LEGITIMATE' at the given threshold.
        confidence: Absolute distance from 0.5, scaled to [0, 1]. 0 = maximally
            uncertain, 1 = maximally confident. This is a simple heuristic,
            not a rigorous uncertainty estimate.
    """
    url_clean = preprocess_url(url, strip_scheme=strip_scheme)

    ids = [vocab.get(ch, UNK_IDX) for ch in url_clean[:max_len]]
    ids = ids + [PAD_IDX] * (max_len - len(ids))
    x = torch.tensor([ids], dtype=torch.long, device=device)

    with torch.no_grad():
        logit = model(x)
        prob = torch.sigmoid(logit).item()

    return {
        "url": url[:120] + ("..." if len(url) > 120 else ""),
        "phishing_probability": round(prob, 4),
        "prediction": "PHISHING" if prob >= threshold else "LEGITIMATE",
        "confidence": round(abs(prob - 0.5) * 2, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict phishing probability for a URL using a trained Bi-LSTM.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--url",
        type=str,
        required=True,
        help="URL to classify.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/bilstm_phishing_model.pt",
        help="Path to model weights (.pt file).",
    )
    parser.add_argument(
        "--vocab",
        type=str,
        default="artifacts/vocab.json",
        help="Path to vocab.json.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="artifacts/config.json",
        help="Path to config.json.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold for the PHISHING label. Default 0.5.",
    )
    parser.add_argument(
        "--keep-scheme",
        action="store_true",
        help="Do NOT strip https://http:// prefixes (may cause distribution shift).",
    )
    args = parser.parse_args()

    model, config, device = load_model(args.model, args.config)
    vocab = load_vocab(args.vocab)

    result = predict_url(
        args.url,
        model,
        vocab,
        device,
        max_len=config.get("max_len", DEFAULT_MAX_LEN),
        threshold=args.threshold,
        strip_scheme=not args.keep_scheme,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
