# Results

This folder contains training and evaluation visualizations.

## Files

- **`bilstm_results.png`** — Four-panel figure:
  - Training and validation loss curves (shows the early-stopping trigger point)
  - Validation metrics (accuracy, F1, ROC-AUC) across epochs
  - ROC curve on the test set (AUC = 0.986)
  - Precision-Recall curve on the test set

Regenerate by running `python scripts/train_from_scratch.py`.
