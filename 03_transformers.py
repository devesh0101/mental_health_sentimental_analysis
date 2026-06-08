"""
03_transformers.py
───────────────────
Fine-tunes 4 encoder-only transformer models on BOTH datasets:
  - BERT-base-uncased
  - RoBERTa-base
  - DeBERTa-v3-base   (Microsoft)
  - ModernBERT-base   (Answer.AI / LightOn)

Supports RESUME: if encoder_results.json already exists, completed
models are skipped automatically. Safe to re-run after any crash.

Outputs:
  outputs/stats/encoder_results.json
  outputs/models/encoders/<ModelName>_<dataset>/

Usage:
  python 03_transformers.py
"""

import os
import time
import json
import math
import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

import config
import utils

os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
    print("WARNING: No GPU detected. Transformer fine-tuning on CPU is very slow.")

config.ENC_MODELS_DIR.mkdir(parents=True, exist_ok=True)
config.STATS_DIR.mkdir(parents=True, exist_ok=True)

DTYPE = torch.bfloat16 if USE_BF16 else torch.float32


# ── Dataset ───────────────────────────────────────────────────────────────────

class EncoderDataset(Dataset):
    def __init__(self, texts: list, labels: np.ndarray, tokenizer, max_length: int):
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.encodings = tokenizer(
            texts,
            truncation    = True,
            padding       = "max_length",
            max_length    = max_length,
            return_tensors= "pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ── Learning rate schedule ────────────────────────────────────────────────────

def get_linear_warmup_cosine_schedule(
    optimiser: AdamW,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimiser, lr_lambda)


# ── Training / eval loops ─────────────────────────────────────────────────────

def _train_epoch_tqdm(model, pbar, optimiser, scheduler, scaler, use_bf16=True):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    for batch in pbar:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimiser.zero_grad()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            outputs = model(**batch)
            loss    = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.ENC["grad_clip"])
        optimiser.step()
        scheduler.step()
        total_loss += loss.item() * batch["labels"].size(0)
        preds       = outputs.logits.argmax(dim=-1)
        correct    += (preds == batch["labels"]).sum().item()
        total      += batch["labels"].size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, use_bf16=True):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            outputs = model(**batch)
            loss    = outputs.loss
        total_loss += loss.item() * batch["labels"].size(0)
        preds       = outputs.logits.argmax(dim=-1)
        correct    += (preds == batch["labels"]).sum().item()
        total      += batch["labels"].size(0)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(batch["labels"].cpu().tolist())
    return total_loss / total, correct / total, all_preds, all_labels


# ── Model training orchestration ──────────────────────────────────────────────

def train_encoder(
    model_key: str,
    model_hf_name: str,
    dataset_name: str,
    train_texts: list,
    val_texts: list,
    test_texts: list,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    class_names: list,
) -> dict:
    utils.print_header(f"{model_key}  |  {dataset_name.upper()}")
    print(f"  HF model  : {model_hf_name}")
    num_classes = len(class_names)

    # DeBERTa-v3 disentangled attention is numerically unstable in BF16 — use FP32
    MODEL_BF16 = USE_BF16 and (model_key != "DeBERTa")
    if not MODEL_BF16 and USE_BF16:
        print(f"  Precision : FP32 (BF16 disabled for {model_key} — numerical stability)")

    # ── Load tokenizer ────────────────────────────────────────────────────────
    print("  Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_hf_name, use_fast=True)

    # ── Build datasets ────────────────────────────────────────────────────────
    max_len = config.ENC["max_length"]
    print(f"  Tokenising (max_length={max_len})...")

    # ModernBERT eager attention segfaults at large batch sizes — cap at 8
    bs = 8 if model_key == "ModernBERT" else config.ENC["batch_size"]
    if model_key == "ModernBERT":
        print(f"  Batch size : 8 (reduced for ModernBERT stability)")
    train_loader = DataLoader(
        EncoderDataset(train_texts, y_train, tokenizer, max_len),
        batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(
        EncoderDataset(val_texts, y_val, tokenizer, max_len),
        batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(
        EncoderDataset(test_texts, y_test, tokenizer, max_len),
        batch_size=bs, shuffle=False, num_workers=2, pin_memory=True)

    # ── Load model ────────────────────────────────────────────────────────────
    print("  Loading model weights...")
    load_kwargs = dict(num_labels=num_classes, ignore_mismatched_sizes=True)

    if model_key == "ModernBERT":
        # Disable fused/flash kernels that cause segfaults; force math backend
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_hf_name,
                attn_implementation="flash_attention_2",
                torch_dtype=DTYPE if USE_BF16 else None,
                **load_kwargs,
            )
            print("  Using flash_attention_2")
        except Exception as e:
            print(f"  Flash attention unavailable ({e}), using eager.")
            model = AutoModelForSequenceClassification.from_pretrained(
                model_hf_name, **load_kwargs
            )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_hf_name, **load_kwargs
        )

    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params / 1e6:.1f}M")

    # Sanity check — catch nan weights before training starts
    has_nan = any(p.isnan().any().item() for p in model.parameters())
    if has_nan:
        raise RuntimeError("NaN detected in model weights after loading. Aborting.")

    # ── Optimiser and schedule ────────────────────────────────────────────────
    # DeBERTa-v3 disentangled attention explodes at 2e-5 — use 5e-6 with more warmup
    if model_key == "DeBERTa":
        lr           = 5e-6
        warmup_ratio = 0.2
        print(f"  LR override : {lr} (warmup 20%) for DeBERTa stability")
    else:
        lr           = config.ENC["learning_rate"]
        warmup_ratio = config.ENC["warmup_ratio"]

    num_epochs      = config.ENC["max_epochs"]
    steps_per_epoch = len(train_loader)
    total_steps     = num_epochs * steps_per_epoch
    warmup_steps    = int(total_steps * warmup_ratio)

    optimiser = AdamW(
        model.parameters(),
        lr           = lr,
        weight_decay = config.ENC["weight_decay"],
        eps          = 1e-6,   # slightly larger eps improves stability for DeBERTa
    )
    scheduler = get_linear_warmup_cosine_schedule(optimiser, warmup_steps, total_steps)

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val_loss  = float("inf")
    best_val_acc   = 0.0
    patience_count = 0
    best_epoch     = 0
    best_weights   = None

    t0 = time.time()
    print(f"  Training for up to {num_epochs} epochs "
          f"(early stop patience={config.ENC['patience']})...")

    for epoch in range(1, num_epochs + 1):
        pbar = tqdm(train_loader, desc=f"  Epoch {epoch:02d}/{num_epochs}",
                    ncols=90, leave=False)
        train_loss, train_acc = _train_epoch_tqdm(
            model, pbar, optimiser, scheduler, scaler=None, use_bf16=MODEL_BF16
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, use_bf16=MODEL_BF16)

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss,   5))
        history["val_accuracy"].append(round(val_acc, 5))

        print(f"  Epoch {epoch:02d} | train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        import math as _math
        if not _math.isnan(val_loss) and val_loss < best_val_loss:
            best_val_loss  = val_loss
            best_val_acc   = val_acc
            best_epoch     = epoch
            patience_count = 0
            best_weights   = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1
            if patience_count >= config.ENC["patience"]:
                print(f"  Early stop at epoch {epoch} (best: {best_epoch})")
                break

    training_time = time.time() - t0

    # ── Test evaluation with best weights ─────────────────────────────────────
    if best_weights is None:
        print("  WARNING: no valid checkpoint (all losses nan). Using final weights.")
        best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_epoch   = num_epochs

    model.load_state_dict(best_weights)
    model.to(device)
    _, _, test_preds, test_labels = evaluate(model, test_loader, use_bf16=MODEL_BF16)

    y_pred = np.array(test_preds)
    y_true = np.array(test_labels)

    metrics = utils.compute_all_metrics(y_true, y_pred, class_names)
    ci      = utils.bootstrap_ci(y_true, y_pred)

    result = {
        "model_name":         model_key,
        "model_hf_name":      model_hf_name,
        "model_type":         "encoder",
        "dataset":            dataset_name,
        "split":              "test",
        "accuracy":           metrics["accuracy"],
        "accuracy_ci":        list(ci["accuracy"]),
        "precision_macro":    metrics["precision_macro"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_macro":       metrics["recall_macro"],
        "recall_weighted":    metrics["recall_weighted"],
        "f1_macro":           metrics["f1_macro"],
        "f1_weighted":        metrics["f1_weighted"],
        "f1_macro_ci":        list(ci["f1_macro"]),
        "per_class":          metrics["per_class"],
        "confusion_matrix":   metrics["confusion_matrix"],
        "class_names":        class_names,
        "training_history":   history,
        "best_epoch":         best_epoch,
        "best_val_accuracy":  round(best_val_acc, 4),
        "predictions":        y_pred.tolist(),
        "true_labels":        y_true.tolist(),
        "training_time_s":    round(training_time, 2),
        "n_parameters_M":     round(n_params / 1e6, 2),
    }

    utils.print_result_summary(result)

    # ── Save model ─────────────────────────────────────────────────────────────
    tag      = f"{model_key}_{dataset_name}"
    save_dir = config.ENC_MODELS_DIR / tag
    save_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_weights)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"  Model saved → outputs/models/encoders/{tag}/")

    return result


# ── Data preparation ──────────────────────────────────────────────────────────

def prepare_encoder_data(dataset_name: str):
    if dataset_name == "mental_health":
        train_df, val_df, test_df = utils.load_mental_health_splits()
        class_names = config.MH_CLASSES
    else:
        tw_train, tw_val = utils.load_twitter_data()
        train_df, val_df, test_df = tw_train, tw_val, tw_val
        class_names = config.TWITTER_CLASSES

    le = LabelEncoder()
    le.fit(class_names)
    class_names_enc = list(le.classes_)

    train_texts = utils.batch_preprocess(train_df["text"], utils.preprocess_minimal, "train")
    val_texts   = utils.batch_preprocess(val_df["text"],   utils.preprocess_minimal, "val")
    test_texts  = utils.batch_preprocess(test_df["text"],  utils.preprocess_minimal, "test")

    y_train = le.transform(train_df["label"])
    y_val   = le.transform(val_df["label"])
    y_test  = le.transform(test_df["label"])

    return train_texts, val_texts, test_texts, y_train, y_val, y_test, class_names_enc


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    utils.print_header("03 — TRANSFORMER ENCODER TRAINING")

    # ── Resume: load any already-completed results ─────────────────────────
    if config.ENC_STATS_FILE.exists():
        with open(config.ENC_STATS_FILE) as f:
            all_results = json.load(f)
        completed = {(r["model_name"], r["dataset"]) for r in all_results}
        print(f"  Resuming: {len(completed)} model(s) already done — skipping them.")
    else:
        all_results = []
        completed   = set()

    for dataset_name in ["mental_health", "twitter"]:
        print(f"\n{'='*60}\n  Dataset: {dataset_name}\n{'='*60}")

        needed = [k for k in config.ENCODER_MODELS if (k, dataset_name) not in completed]
        if not needed:
            print(f"  All models for {dataset_name} already complete. Skipping.")
            continue

        train_texts, val_texts, test_texts, y_train, y_val, y_test, class_names = \
            prepare_encoder_data(dataset_name)

        dataset_results = [r for r in all_results if r.get("dataset") == dataset_name]

        for model_key, model_hf in config.ENCODER_MODELS.items():
            if (model_key, dataset_name) in completed:
                print(f"  Skipping {model_key} ({dataset_name}) — already in checkpoint.")
                continue

            torch.cuda.empty_cache() if device.type == "cuda" else None

            try:
                result = train_encoder(
                    model_key, model_hf, dataset_name,
                    train_texts, val_texts, test_texts,
                    y_train, y_val, y_test,
                    class_names,
                )
            except Exception as e:
                print(f"\n  ERROR training {model_key} on {dataset_name}: {e}")
                print(f"  Skipping this model and continuing.")
                continue

            dataset_results.append(result)
            all_results.append(result)
            completed.add((model_key, dataset_name))

            with open(config.ENC_STATS_FILE, "w") as f:
                json.dump(all_results, f, indent=2, default=utils._json_serialise)
            print(f"  Checkpoint saved → encoder_results.json")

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

    # ── Final save ────────────────────────────────────────────────────────────
    with open(config.ENC_STATS_FILE, "w") as f:
        json.dump(all_results, f, indent=2, default=utils._json_serialise)
    print(f"\n  All encoder results saved → {config.ENC_STATS_FILE.relative_to(config.ROOT)}")

    print("\n" + "═"*75)
    print(f"  {'Model':<15} {'Dataset':<15} {'Accuracy':>9} {'F1-Macro':>9} {'Params(M)':>10}")
    print("─"*75)
    for r in all_results:
        if r.get("skipped") or r.get("accuracy") is None:
            print(f"  {r['model_name']:<15} {r['dataset']:<15} {'SKIPPED':>9} {'—':>9} "
                  f"{r.get('n_parameters_M',0):>10.1f}")
        else:
            print(f"  {r['model_name']:<15} {r['dataset']:<15} "
                  f"{r['accuracy']:>9.4f} {r['f1_macro']:>9.4f} "
                  f"{r.get('n_parameters_M',0):>10.1f}")
    print("═"*75)
    print("\n  Script 03 complete. Run 04_generate_plots.py next.")


if __name__ == "__main__":
    main()