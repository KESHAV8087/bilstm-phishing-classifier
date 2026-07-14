# Character-Level Bi-LSTM for Phishing URL Detection

A PyTorch implementation of a character-level bidirectional LSTM (Long Short-Term Memory) classifier that detects phishing URLs from raw URL strings alone — no page fetch required.

**Test results on 7,500 held-out URLs:** 95.4% accuracy, 0.900 F1, **0.986 ROC-AUC**.

## Motivation

In deployment, fetching the page content of a suspicious URL is slow and potentially risky — by the time you've fetched, you may have already loaded malicious content. This project explores whether we can classify URLs as phishing or legitimate using only the URL string itself, treating it as a sequence of characters.

This is a rebuild of my undergraduate thesis project ([Adkar & Somaiya, IJSDR 2023](https://www.ijsdr.org/)), rewritten from scratch on a larger dataset with more rigorous methodology. See [Honest Notes on the Rebuild](#honest-notes-on-the-rebuild) below for why this version reports different numbers than the original paper.

## Approach

**Character-level tokenization.** URLs are not natural language — homograph attacks like `paypa1` or `g00gle` would be lost to word-level tokenizers. Character-level input keeps the model close to the actual attack surface.

**Bidirectional LSTM.** Phishing signals can appear anywhere in a URL: suspicious top-level domain at the end, misspelled brand at the start, obfuscated path in the middle. Bidirectional context lets the model see patterns regardless of position.

**Max-pooling over time.** Collapses variable-length sequence representations into a single vector, focusing on the most discriminative timestep rather than diluting the signal with averaging or biasing toward the sequence end (as using the final hidden state would).

## Architecture

```
Input: (batch, 200) integer token IDs, vocab size 165
   |
   v
Embedding (165 -> 64, padding_idx=0)
   |
   v
Bidirectional LSTM (1 layer, hidden dim 128) -> (batch, 200, 256)
   |
   v
Max-pool over time -> (batch, 256)
   |
   v
Dropout (0.3)
   |
   v
Linear (256 -> 1) -> logit
   |
   v
Sigmoid -> phishing probability
```

**Total parameters: ~209,000.** Deliberately small — matched to the 35,000-example training set to avoid overfitting.

## Results

Held-out test set (7,500 URLs, never seen during training or validation):

| Metric | Score |
|---|---|
| Accuracy | 95.41% |
| Precision (phishing) | 88.86% |
| Recall (phishing) | 91.07% |
| F1 (phishing) | 0.8995 |
| **ROC-AUC** | **0.9862** |

**Confusion matrix:**

|  | Predicted Legit | Predicted Phishing |
|---|---:|---:|
| **Actual Legit** | 5,617 | 193 |
| **Actual Phishing** | 151 | 1,539 |

ROC-AUC is the strongest number here because it's threshold-independent — at any operating point, the model correctly ranks a random phishing URL above a random legitimate URL 98.6% of the time.

## Honest Notes on the Rebuild

The original 2023 paper reported ~99% accuracy. This rebuild reports 95.4%. The gap is real and I want to be upfront about it.

**Why the numbers differ:**

- **Deduplication before splitting.** The full dataset contains ~8% exact-duplicate URLs. Without deduplication, the same URL can appear in both training and test, inflating accuracy. This rebuild removes 42,000 duplicates before any split.
- **Explicit leakage checks.** After the stratified 70/15/15 split, this rebuild verifies zero URL overlap between train, validation, and test sets via set intersection. The original paper did not do this.
- **Larger dataset.** The original used a smaller subset; this rebuild uses a stratified 50,000-URL subsample from a 549,000-URL corpus, preserving the class distribution.
- **Held-out test set touched exactly once.** All hyperparameter decisions are made on the validation set only.

The 95.4% is what falls out of a methodologically rigorous evaluation. I trust it more than the original paper's 99% and think it is the honest number.

## Known Failure Mode: Distribution Shift on `https://`

During deployment testing, the model classified `https://www.google.com` as phishing with probability 0.997.

**Diagnosis:** only 0.03% of training URLs contained the `https://` prefix. The scheme was effectively out-of-distribution. The model saw unfamiliar leading characters and interpreted the anomaly as phishing-like.

**Fix:** stripping the scheme to match training-time preprocessing dropped the probability from 0.997 to 0.487 — the model correctly signaling "I am not sure."

**Lessons:**

1. Training-time and deployment-time preprocessing must match exactly. Preprocessing mismatch produces silent failures.
2. A raw probability output without an uncertainty estimate can be *confidently wrong*. The model had no mechanism to signal "I have not seen this kind of input before."

The second lesson motivates the future-work direction below.

## Future Work

- **Uncertainty estimation.** The single biggest gap. Options: temperature scaling for calibration, Monte Carlo dropout for epistemic uncertainty, or a small deep ensemble. Any of these would let the model flag inputs like the `https://` case as low-confidence rather than confidently misclassifying them.
- **Temporal evaluation.** Held-out URLs from the same time period as training do not test generalization to novel phishing campaigns. Train-on-past, test-on-future evaluation would measure real robustness.
- **Domain-level deduplication.** Current deduplication is at URL level; domain-level leakage (e.g., `badsite.com/login` in train, `badsite.com/account` in test) is not caught. A stricter split would strengthen the generalization claim.
- **Interpretability.** Indirect evidence (a 14-point accuracy gap over a length-only baseline) suggests the model learned real character-sequence patterns, but direct saliency or attribution analysis on the character embeddings would strengthen this claim.

## Repository Structure

```
bilstm-phishing-classifier/
├── README.md                        <- You are here
├── LICENSE                          <- MIT
├── requirements.txt                 <- Pinned dependencies
├── .gitignore
├── notebooks/
│   └── phishing_bilstm.ipynb        <- End-to-end training walkthrough
├── src/
│   ├── __init__.py
│   ├── model.py                     <- Bi-LSTM architecture
│   ├── data.py                      <- Dataset, tokenizer, DataLoader
│   ├── train.py                     <- Training loop + early stopping
│   └── inference.py                 <- Standalone predict function
├── scripts/
│   ├── download_data.py             <- Fetch dataset from Kaggle
│   └── train_from_scratch.py        <- End-to-end training script
├── artifacts/
│   ├── bilstm_phishing_model.pt     <- Trained model weights
│   ├── vocab.json                   <- Character vocabulary
│   └── config.json                  <- Hyperparameters and test metrics
├── results/
│   └── bilstm_results.png           <- Training curves, ROC, PR curves
└── data/
    └── README.md                    <- Dataset download instructions
```

## Quickstart

```bash
git clone https://github.com/KESHAV8087/bilstm-phishing-classifier.git
cd bilstm-phishing-classifier
pip install -r requirements.txt

# Option 1: Use the pretrained model for inference
python -m src.inference --url "paypa1-secure-login.tk/verify"

# Option 2: Retrain from scratch (requires downloading data first)
python scripts/download_data.py
python scripts/train_from_scratch.py
```

## Dataset

This project uses the [Phishing Site URLs dataset](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls) by Taruna Vyas on Kaggle (~549,000 URLs, aggregated from PhishTank for phishing examples and Common Crawl for legitimate examples).

The raw dataset is not committed to this repository. To download it, see [data/README.md](data/README.md) or run:

```bash
python scripts/download_data.py
```

You will need a Kaggle API token — instructions in `data/README.md`.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- pandas, numpy, scikit-learn
- matplotlib (for plots)
- Optional: GPU (CUDA) for faster training; CPU works but is 10-20x slower

See `requirements.txt` for exact pins.

## Reproducing the Results

All training uses `random_state=42` for both the data split and the model initialization. Running `python scripts/train_from_scratch.py` should reproduce the reported metrics within noise (small variation from CUDA non-determinism on GPU; CPU should be deterministic).

Training time: ~1 minute on a Colab T4 GPU, ~15-20 minutes on CPU.

## Citation

If you find this useful, feel free to reference it:

```
Adkar, K. (2026). Character-Level Bi-LSTM for Phishing URL Detection.
GitHub: https://github.com/KESHAV8087/bilstm-phishing-classifier
```

Original undergraduate paper:

```
Adkar, K. G., & Somaiya, S. (2023). Phishing URL Detection Using Machine
Learning. International Journal of Scientific Development and Research (IJSDR).
```

## License

MIT. See [LICENSE](LICENSE).

## Contact

Keshav Adkar
- Email: adkarkeshav@gmail.com
- LinkedIn: [keshav-girish-adkar-35b36a140](https://www.linkedin.com/in/keshav-girish-adkar-35b36a140/)
- Portfolio: [keshav8087.github.io](https://keshav8087.github.io/)
