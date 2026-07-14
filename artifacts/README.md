# Artifacts

This folder contains the trained model and metadata needed for inference.

## Files (populated after training)

- **`bilstm_phishing_model.pt`** — Trained PyTorch model weights (~2 MB). Load into a `BiLSTMPhishingClassifier` instance built with `build_model_from_config(config)`.
- **`vocab.json`** — Character-to-integer vocabulary mapping. Keys are single characters (plus `<PAD>` and `<UNK>`), values are integer IDs.
- **`config.json`** — Hyperparameters used for training + reported test metrics + confusion matrix. Human-readable JSON.

## How to Populate

If you cloned this repo and these files are missing, either:

1. Copy your existing trained artifacts here (from your Colab download or wherever they live), or
2. Run `python scripts/train_from_scratch.py` to train from scratch and populate this folder.

## Using the Artifacts

```python
from src.inference import load_model, predict_url
from src.data import load_vocab

model, config, device = load_model()
vocab = load_vocab("artifacts/vocab.json")

result = predict_url("paypa1-secure-login.tk/verify", model, vocab, device)
print(result)
```

Or via CLI:

```bash
python -m src.inference --url "paypa1-secure-login.tk/verify"
```
