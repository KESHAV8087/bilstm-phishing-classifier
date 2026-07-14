"""Training loop with early stopping, class-weighted loss, and metric tracking.

The training procedure mirrors what's in the notebook:
- BCEWithLogitsLoss with pos_weight to handle class imbalance
- Adam optimizer with mild L2 regularization
- Gradient clipping to prevent occasional LSTM instabilities
- Early stopping on validation loss with a small patience
- Best-checkpoint restoration at the end
"""

import copy
import time
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    clip_grad: float = 1.0,
) -> float:
    """Run one training epoch. Returns average loss weighted by batch size."""
    model.train()  # enables dropout
    total_loss = 0.0
    n_seen = 0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()

        # Gradient clipping guards against rare exploding gradients in LSTMs
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        n_seen += xb.size(0)
    return total_loss / n_seen


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate on a loader. Returns (metrics_dict, probs, labels).

    metrics_dict contains: loss, accuracy, precision, recall, f1, roc_auc.
    probs and labels are the full arrays across the loader, useful for
    downstream plotting (ROC/PR curves, confusion matrix).
    """
    model.eval()  # disables dropout
    total_loss = 0.0
    n_seen = 0
    all_probs = []
    all_labels = []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * xb.size(0)
        n_seen += xb.size(0)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(yb.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels).astype(int)
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "loss":      total_loss / n_seen,
        "accuracy":  accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall":    recall_score(labels, preds, zero_division=0),
        "f1":        f1_score(labels, preds, zero_division=0),
        "roc_auc":   roc_auc_score(labels, probs),
    }
    return metrics, probs, labels


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    n_pos: int,
    n_neg: int,
    max_epochs: int = 10,
    patience: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    verbose: bool = True,
) -> tuple[nn.Module, list[dict]]:
    """Train with early stopping on validation loss.

    Args:
        model: BiLSTMPhishingClassifier instance.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        device: torch.device where the model lives.
        n_pos: Number of positive (phishing) examples in the training set.
        n_neg: Number of negative (legitimate) examples in the training set.
            Used to compute pos_weight for BCEWithLogitsLoss.
        max_epochs: Upper bound on training epochs.
        patience: How many consecutive non-improving validation epochs to
            tolerate before stopping. Default 2 - one bad epoch can be noise,
            two consecutive bad epochs is a real degradation signal.
        lr: Learning rate for Adam.
        weight_decay: L2 regularization strength for Adam.
        verbose: If True, print a training table each epoch.

    Returns:
        (trained_model_with_best_weights_restored, training_history_list_of_dicts)
    """
    pos_weight_val = n_neg / n_pos
    pos_weight = torch.tensor([pos_weight_val], device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history: list[dict] = []

    if verbose:
        print(f"Training on {device} for up to {max_epochs} epochs (patience={patience})")
        print(f"pos_weight: {pos_weight_val:.3f}\n")
        print(
            f"{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>9} | "
            f"{'Val Acc':>8} | {'Val F1':>7} | {'Val AUC':>8} | {'Time':>5}"
        )
        print("-" * 75)

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
                "val_f1": val_metrics["f1"],
                "val_auc": val_metrics["roc_auc"],
            }
        )

        if verbose:
            print(
                f"{epoch:>5} | {train_loss:>10.4f} | {val_metrics['loss']:>9.4f} | "
                f"{val_metrics['accuracy']:>8.4f} | {val_metrics['f1']:>7.4f} | "
                f"{val_metrics['roc_auc']:>8.4f} | {elapsed:>4.1f}s"
            )

        # Early stopping: track best-so-far by val_loss and stop if no
        # improvement for `patience` consecutive epochs.
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                if verbose:
                    print(f"\nEarly stopping at epoch {epoch} (no improvement for {patience} epochs).")
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    if verbose:
        print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")

    return model, history
