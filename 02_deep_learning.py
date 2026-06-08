"""
02_deep_learning.py
────────────────────
Trains and evaluates 6 deep learning architectures on BOTH datasets:
  - SimpleRNN
  - LSTM
  - GRU
  - TextCNN
  - CNN-LSTM Hybrid
  - CNN-GRU Hybrid

Each model uses:
  • Vocabulary built from training set only
  • AdamW optimiser + ReduceLROnPlateau scheduler
  • Early stopping (patience configurable in config.py)
  • BF16 mixed precision (RTX 5080 / Ampere+)
  • Full epoch-by-epoch training history saved

Outputs:
  outputs/stats/dl_results.json
  outputs/models/dl/<model>_<dataset>.pt

Usage:
  python 02_deep_learning.py
"""

import time
import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from sklearn.preprocessing import LabelEncoder

import config
import utils

# ── Device setup ─────────────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nDevice: {device}")
if device.type == "cuda":
    print(f"GPU   : {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    USE_BF16 = torch.cuda.is_bf16_supported()
    print(f"BF16  : {USE_BF16}")
else:
    USE_BF16 = False

config.DL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
config.STATS_DIR.mkdir(parents=True, exist_ok=True)

DTYPE = torch.bfloat16 if USE_BF16 else torch.float32


# ── Dataset ──────────────────────────────────────────────────────────────────

class TextDataset(Dataset):
    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.X = torch.tensor(sequences, dtype=torch.long)
        self.y = torch.tensor(labels,    dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── Model architectures ───────────────────────────────────────────────────────

class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes, dropout):
        super().__init__()
        self.embed   = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn     = nn.RNN(embed_dim, hidden_size, batch_first=True,
                              dropout=dropout if dropout > 0 else 0)
        self.drop    = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.embed(x)
        _, h = self.rnn(x)
        return self.fc(self.drop(h.squeeze(0)))


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm  = nn.LSTM(embed_dim, hidden_size, batch_first=True,
                             dropout=dropout if dropout > 0 else 0)
        self.drop  = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.embed(x)
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h.squeeze(0)))


class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru   = nn.GRU(embed_dim, hidden_size, batch_first=True,
                            dropout=dropout if dropout > 0 else 0)
        self.drop  = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.embed(x)
        _, h = self.gru(x)
        return self.fc(self.drop(h.squeeze(0)))


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_classes, num_filters, kernel_sizes, dropout):
        super().__init__()
        self.embed  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs  = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, ks) for ks in kernel_sizes
        ])
        self.drop   = nn.Dropout(dropout)
        self.fc     = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        x = self.embed(x).transpose(1, 2)           # (B, E, L)
        x = [F.relu(conv(x)) for conv in self.convs]
        x = [F.max_pool1d(xi, xi.size(2)).squeeze(2) for xi in x]
        x = torch.cat(x, dim=1)
        return self.fc(self.drop(x))


class CNNLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_filters, cnn_kernel,
                 hidden_size, num_classes, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv  = nn.Conv1d(embed_dim, num_filters, cnn_kernel,
                               padding=cnn_kernel // 2)
        self.pool  = nn.MaxPool1d(2)
        self.lstm  = nn.LSTM(num_filters, hidden_size, batch_first=True,
                             dropout=dropout if dropout > 0 else 0)
        self.drop  = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.embed(x).transpose(1, 2)
        x = F.relu(self.conv(x))
        x = self.pool(x).transpose(1, 2)
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h.squeeze(0)))


class CNNGRUClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_filters, cnn_kernel,
                 hidden_size, num_classes, dropout):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv  = nn.Conv1d(embed_dim, num_filters, cnn_kernel,
                               padding=cnn_kernel // 2)
        self.pool  = nn.MaxPool1d(2)
        self.gru   = nn.GRU(num_filters, hidden_size, batch_first=True,
                            dropout=dropout if dropout > 0 else 0)
        self.drop  = nn.Dropout(dropout)
        self.fc    = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.embed(x).transpose(1, 2)
        x = F.relu(self.conv(x))
        x = self.pool(x).transpose(1, 2)
        _, h = self.gru(x)
        return self.fc(self.drop(h.squeeze(0)))


def get_model(name: str, vocab_size: int, num_classes: int) -> nn.Module:
    d = config.DL
    kw = dict(vocab_size=vocab_size, embed_dim=d["embed_dim"],
              num_classes=num_classes, dropout=d["dropout"])
    if name == "SimpleRNN":
        return RNNClassifier(**kw, hidden_size=d["hidden_size"])
    elif name == "LSTM":
        return LSTMClassifier(**kw, hidden_size=d["hidden_size"])
    elif name == "GRU":
        return GRUClassifier(**kw, hidden_size=d["hidden_size"])
    elif name == "TextCNN":
        return TextCNN(**kw, num_filters=d["num_filters"],
                       kernel_sizes=d["kernel_sizes"])
    elif name == "CNN-LSTM":
        return CNNLSTMClassifier(**kw, num_filters=d["num_filters"],
                                  cnn_kernel=d["cnn_kernel"],
                                  hidden_size=d["hidden_size"])
    elif name == "CNN-GRU":
        return CNNGRUClassifier(**kw, num_filters=d["num_filters"],
                                 cnn_kernel=d["cnn_kernel"],
                                 hidden_size=d["hidden_size"])
    else:
        raise ValueError(f"Unknown model: {name}")


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimiser, scaler):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimiser.zero_grad()
        with torch.autocast(device_type=device.type, dtype=DTYPE, enabled=USE_BF16):
            logits = model(X)
            loss   = criterion(logits, y)
        if USE_BF16:
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        else:
            loss.backward()
            optimiser.step()
        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=DTYPE, enabled=USE_BF16):
            logits = model(X)
            loss   = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds = logits.argmax(1)
        correct    += (preds == y).sum().item()
        total      += len(y)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(y.cpu().tolist())
    return total_loss / total, correct / total, all_preds, all_labels


def train_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_names: list,
    dataset_name: str,
    num_classes: int,
) -> dict:
    utils.print_header(f"{model_name}  |  {dataset_name.upper()}")

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimiser = AdamW(model.parameters(),
                      lr=config.DL["learning_rate"],
                      weight_decay=config.DL["weight_decay"])
    scheduler = ReduceLROnPlateau(optimiser, mode="min", factor=0.5,
                                  patience=2)
    scaler    = torch.cuda.amp.GradScaler(enabled=USE_BF16)

    history   = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_loss   = float("inf")
    best_val_acc    = 0.0
    patience_count  = 0
    best_epoch      = 0
    best_state      = None

    t0 = time.time()
    pbar = tqdm(range(1, config.DL["max_epochs"] + 1),
                desc=f"  {model_name}", ncols=90)

    for epoch in pbar:
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimiser, scaler)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_accuracy"].append(round(val_acc, 5))

        pbar.set_postfix({
            "tr_loss": f"{train_loss:.4f}",
            "vl_loss": f"{val_loss:.4f}",
            "vl_acc":  f"{val_acc:.4f}",
        })

        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_val_acc   = val_acc
            best_epoch     = epoch
            patience_count = 0
            best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= config.DL["patience"]:
                print(f"\n  Early stop at epoch {epoch} (best: {best_epoch})")
                break

    training_time = time.time() - t0

    # ── Test evaluation with best weights ─────────────────────────────────────
    model.load_state_dict(best_state)
    model.to(device)
    _, _, test_preds, test_labels = evaluate(model, test_loader, criterion)

    y_pred = np.array(test_preds)
    y_true = np.array(test_labels)

    metrics = utils.compute_all_metrics(y_true, y_pred, class_names)
    ci      = utils.bootstrap_ci(y_true, y_pred)

    result = {
        "model_name":      model_name,
        "model_type":      "dl",
        "dataset":         dataset_name,
        "split":           "test",
        "accuracy":        metrics["accuracy"],
        "accuracy_ci":     list(ci["accuracy"]),
        "precision_macro": metrics["precision_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_macro":    metrics["recall_macro"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_macro":        metrics["f1_macro"],
        "f1_weighted":     metrics["f1_weighted"],
        "f1_macro_ci":     list(ci["f1_macro"]),
        "per_class":       metrics["per_class"],
        "confusion_matrix":metrics["confusion_matrix"],
        "class_names":     class_names,
        "training_history":history,
        "best_epoch":      best_epoch,
        "best_val_accuracy": round(best_val_acc, 4),
        "predictions":     y_pred.tolist(),
        "true_labels":     y_true.tolist(),
        "training_time_s": round(training_time, 2),
        "n_parameters":    n_params,
    }

    utils.print_result_summary(result)

    # ── Save model ─────────────────────────────────────────────────────────────
    tag = f"{model_name}_{dataset_name}"
    save_path = config.DL_MODELS_DIR / f"{tag}.pt"
    torch.save(best_state, save_path)
    print(f"  Model saved → outputs/models/dl/{tag}.pt")

    return result


# ── Data preparation ──────────────────────────────────────────────────────────

def prepare_dl_data(dataset_name: str):
    """
    Returns (train_loader, val_loader, test_loader, class_names, vocab_size).
    For Twitter: uses provided train/val as train and val=test.
    For MH: uses saved splits.
    """
    d = config.DL

    if dataset_name == "mental_health":
        train_df, val_df, test_df = utils.load_mental_health_splits()
        class_names = config.MH_CLASSES
    else:
        tw_train, tw_val = utils.load_twitter_data()
        train_df, test_df = tw_train, tw_val
        val_df            = tw_val
        class_names       = config.TWITTER_CLASSES

    le = LabelEncoder()
    le.fit(class_names)
    class_names = list(le.classes_)

    # Minimal preprocessing for DL (keep more tokens than classical)
    print(f"  Preprocessing texts...")
    X_train_raw = utils.batch_preprocess(train_df["text"], utils.preprocess_classical, "train")
    X_val_raw   = utils.batch_preprocess(val_df["text"],   utils.preprocess_classical, "val")
    X_test_raw  = utils.batch_preprocess(test_df["text"],  utils.preprocess_classical, "test")

    # Build vocabulary from training data only
    vocab = utils.build_vocab(X_train_raw, max_vocab=d["vocab_size"])
    vocab_size = len(vocab)
    print(f"  Vocab size: {vocab_size:,}")

    # Tokenise and pad
    X_train = utils.texts_to_sequences(X_train_raw, vocab, d["max_len"])
    X_val   = utils.texts_to_sequences(X_val_raw,   vocab, d["max_len"])
    X_test  = utils.texts_to_sequences(X_test_raw,  vocab, d["max_len"])

    y_train = le.transform(train_df["label"])
    y_val   = le.transform(val_df["label"])
    y_test  = le.transform(test_df["label"])

    bs = d["batch_size"]
    train_loader = DataLoader(TextDataset(X_train, y_train), batch_size=bs, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(TextDataset(X_val,   y_val),   batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(TextDataset(X_test,  y_test),  batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

    # Save vocab for reproducibility
    vocab_path = config.DL_MODELS_DIR / f"vocab_{dataset_name}.json"
    with open(vocab_path, "w") as f:
        json.dump(vocab, f)

    return train_loader, val_loader, test_loader, class_names, vocab_size


# ── Main ──────────────────────────────────────────────────────────────────────

MODEL_NAMES = ["SimpleRNN", "LSTM", "GRU", "TextCNN", "CNN-LSTM", "CNN-GRU"]


def main():
    utils.print_header("02 — DEEP LEARNING TRAINING")

    all_results = []

    for dataset_name in ["mental_health", "twitter"]:
        print(f"\n{'='*60}\n  Dataset: {dataset_name}\n{'='*60}")

        train_loader, val_loader, test_loader, class_names, vocab_size = \
            prepare_dl_data(dataset_name)
        num_classes = len(class_names)

        dataset_results = []
        for model_name in MODEL_NAMES:
            model  = get_model(model_name, vocab_size, num_classes)
            result = train_model(
                model_name, model,
                train_loader, val_loader, test_loader,
                class_names, dataset_name, num_classes,
            )
            dataset_results.append(result)
            all_results.append(result)

        # ── McNemar tests ──────────────────────────────────────────────────────
        print(f"\n── McNemar pairwise tests ({dataset_name}) ──")
        mcnemar_results = utils.run_all_mcnemar_tests(dataset_results)
        for t in mcnemar_results:
            sig = "✓" if t["significant"] else "✗"
            print(f"  {sig} {t['model_a']} vs {t['model_b']}: p={t['pvalue']:.4f}")

        for r in dataset_results:
            r["mcnemar_tests"] = [
                t for t in mcnemar_results
                if t["model_a"] == r["model_name"] or t["model_b"] == r["model_name"]
            ]

    # ── Save all results ──────────────────────────────────────────────────────
    with open(config.DL_STATS_FILE, "w") as f:
        json.dump(all_results, f, indent=2, default=utils._json_serialise)
    print(f"\n  All DL results saved → {config.DL_STATS_FILE.relative_to(config.ROOT)}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "═"*70)
    print(f"  {'Model':<20} {'Dataset':<15} {'Accuracy':>9} {'F1-Macro':>9} {'Epochs':>7}")
    print("─"*70)
    for r in all_results:
        print(f"  {r['model_name']:<20} {r['dataset']:<15} "
              f"{r['accuracy']:>9.4f} {r['f1_macro']:>9.4f} "
              f"{r['best_epoch']:>7}")
    print("═"*70)
    print("\n  Script 02 complete. Run 03_transformers.py next.")


if __name__ == "__main__":
    main()