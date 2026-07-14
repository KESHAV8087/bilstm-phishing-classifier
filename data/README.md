# Dataset

The raw dataset is **not committed** to this repository. Please download it from Kaggle before running training.

## Source

**[Phishing Site URLs](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls)** by Taruna Vyas on Kaggle.

- ~549,000 URLs
- Two columns: `URL` and `label` (`good` / `bad`)
- Aggregated from PhishTank (phishing) and Common Crawl (legitimate)

## How to Download

### Option 1: Using the download script (recommended)

```bash
python scripts/download_data.py
```

This requires Kaggle API credentials set up in `~/.kaggle/kaggle.json`. See [Kaggle API docs](https://github.com/Kaggle/kaggle-api#api-credentials).

### Option 2: Manual download

1. Visit https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls
2. Click "Download"
3. Unzip and place `phishing_site_urls.xlsx` (or `.csv`) in this `data/` directory

## Preprocessing

The training script automatically:

- Drops nulls
- Removes exact-duplicate URLs (this drops ~8% of the data and is critical for preventing train/test leakage)
- Strips stray whitespace and control characters
- Stratified subsamples to 50,000 URLs, preserving class distribution
- Splits 70/15/15 stratified train/val/test with an explicit set-intersection leakage check

See `src/data.py` for details.

## Licensing

Please respect the [Kaggle dataset's licensing terms](https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls) when using it.
