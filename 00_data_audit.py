"""
00_data_audit.py
─────────────────
Gate script. Run this FIRST before any training.

What it does:
  1. Loads and inspects both raw datasets.
  2. Reports class distributions, text length stats, and missing values.
  3. Checks for exact duplicates WITHIN each dataset.
  4. Creates and saves the mental health train/val/test splits.
  5. Checks for exact duplicates ACROSS the new train and test splits.
  6. Inspects top TF-IDF features per class (leakage indicator).
  7. Saves audit_results.json and prints a full audit report.

Usage:
  python 00_data_audit.py
"""

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
import utils

# ── Ensure output dirs exist ──────────────────────────────────────────────────
for d in [config.STATS_DIR, config.MH_SPLITS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def inspect_dataset(df: pd.DataFrame, name: str, classes: list) -> dict:
    """Basic stats for a dataset."""
    text_lens = df["text"].str.len()
    token_counts = df["text"].str.split().str.len()
    report = {
        "name":           name,
        "n_rows":         int(len(df)),
        "n_classes":      int(df["label"].nunique()),
        "class_distribution": {
            cls: int((df["label"] == cls).sum())
            for cls in classes if cls in df["label"].values
        },
        "class_proportions": {
            cls: round(float((df["label"] == cls).mean()), 4)
            for cls in classes if cls in df["label"].values
        },
        "text_length": {
            "mean_chars":   round(float(text_lens.mean()), 1),
            "median_chars": round(float(text_lens.median()), 1),
            "max_chars":    int(text_lens.max()),
            "min_chars":    int(text_lens.min()),
            "mean_tokens":  round(float(token_counts.mean()), 1),
            "median_tokens":round(float(token_counts.median()), 1),
        },
        "missing_text":   int(df["text"].isna().sum()),
        "missing_label":  int(df["label"].isna().sum()),
    }
    return report


def exact_duplicate_check(df: pd.DataFrame) -> dict:
    """Check for exact duplicate texts within a single dataframe."""
    n_total  = len(df)
    n_unique = df["text"].str.strip().str.lower().nunique()
    n_dups   = n_total - n_unique
    return {
        "total_rows":   n_total,
        "unique_texts": n_unique,
        "exact_dups":   n_dups,
        "dup_rate":     round(n_dups / n_total, 4) if n_total > 0 else 0.0,
    }


def cross_split_leakage_check(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float = 0.90,
) -> dict:
    """
    Checks for exact duplicates AND near-duplicates (cosine sim > threshold)
    between train and test sets. Near-duplicate check is batched for speed.
    """
    # Exact duplicates
    train_texts = set(train_df["text"].str.strip().str.lower())
    test_texts  = test_df["text"].str.strip().str.lower()
    exact_leaks = int(test_texts.isin(train_texts).sum())

    # Near-duplicate check via TF-IDF cosine similarity
    print("  Running near-duplicate check (TF-IDF cosine similarity)...")
    vec = TfidfVectorizer(max_features=5_000, ngram_range=(1, 2), sublinear_tf=True)
    train_vecs = vec.fit_transform(train_df["text"].fillna(""))
    test_vecs  = vec.transform(test_df["text"].fillna(""))

    batch_size = 500
    near_dup_count = 0
    near_dup_max_sims = []

    for i in range(0, len(test_df), batch_size):
        batch = test_vecs[i : i + batch_size]
        sims  = cosine_similarity(batch, train_vecs)
        max_sims = sims.max(axis=1)
        near_dup_count  += int((max_sims >= threshold).sum())
        near_dup_max_sims.extend(max_sims.tolist())

    return {
        "exact_leakage_count":   exact_leaks,
        "exact_leakage_rate":    round(exact_leaks / len(test_df), 4),
        "near_dup_count":        near_dup_count,
        "near_dup_rate":         round(near_dup_count / len(test_df), 4),
        "near_dup_threshold":    threshold,
        "mean_max_sim_to_train": round(float(np.mean(near_dup_max_sims)), 4),
    }


def top_tfidf_features_per_class(
    df: pd.DataFrame,
    n_top: int = 15,
) -> dict:
    """
    Fit TF-IDF on class centroids to reveal top discriminative tokens.
    High leakage shows source-specific boilerplate instead of psychological terms.
    """
    vec = TfidfVectorizer(max_features=20_000, ngram_range=(1, 2), sublinear_tf=True)
    vec.fit(df["text"].fillna(""))
    fn = vec.get_feature_names_out()

    top_features = {}
    for cls in df["label"].unique():
        subset = df[df["label"] == cls]["text"].fillna("").tolist()
        if not subset:
            continue
        vecs   = vec.transform(subset)
        means  = np.asarray(vecs.mean(axis=0)).flatten()
        top_idx = means.argsort()[-n_top:][::-1]
        top_features[cls] = [fn[i] for i in top_idx]

    return top_features


def print_audit_report(audit: dict) -> None:
    """Print a human-readable audit summary to stdout."""
    utils.print_header("DATA AUDIT REPORT")

    for ds in ["twitter_train", "twitter_val", "mental_health"]:
        r = audit.get(ds, {})
        if not r:
            continue
        print(f"\n── {r['name']} ({r['n_rows']:,} rows, {r['n_classes']} classes) ──")
        print("  Class distribution:")
        for cls, cnt in r["class_distribution"].items():
            pct = r["class_proportions"].get(cls, 0) * 100
            print(f"    {cls:<25} {cnt:>6,}  ({pct:.1f}%)")
        tl = r["text_length"]
        print(f"  Text length: mean {tl['mean_chars']:.0f} chars / "
              f"{tl['mean_tokens']:.0f} tokens | "
              f"max {tl['max_chars']} chars")
        dup = r.get("duplicate_check", {})
        if dup:
            print(f"  Exact dups within dataset: {dup['exact_dups']:,} "
                  f"({dup['dup_rate']*100:.1f}%)")

    print("\n── Leakage check (MH train → test) ──")
    lk = audit.get("leakage_check", {})
    print(f"  Exact leaks  : {lk.get('exact_leakage_count', '?')} "
          f"({lk.get('exact_leakage_rate',0)*100:.2f}% of test set)")
    print(f"  Near-dup leaks (sim≥{lk.get('near_dup_threshold', 0.9)}): "
          f"{lk.get('near_dup_count','?')} "
          f"({lk.get('near_dup_rate',0)*100:.2f}%)")
    print(f"  Mean max cosine sim (test→train): {lk.get('mean_max_sim_to_train','?')}")

    if lk.get("exact_leakage_rate", 0) > 0.02 or lk.get("near_dup_rate", 0) > 0.05:
        print("\n  ⚠  LEAKAGE WARNING: Non-trivial overlap detected.")
        print("     Inspect top TF-IDF features per class in audit_results.json.")
        print("     Consider deduplicating before training.")
    else:
        print("\n  ✓  No significant leakage detected.")

    print("\n── Top TF-IDF features per class (MH dataset) ──")
    for cls, terms in audit.get("top_tfidf_mh", {}).items():
        print(f"  {cls:<25} → {', '.join(terms[:8])}")

    splits = audit.get("splits", {})
    print(f"\n── Splits created ──")
    print(f"  Train : {splits.get('train', '?'):,}")
    print(f"  Val   : {splits.get('val', '?'):,}")
    print(f"  Test  : {splits.get('test', '?'):,}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    utils.print_header("00 — DATA AUDIT")
    t0 = time.time()
    audit = {}

    # ── Twitter ───────────────────────────────────────────────────────────────
    print("\n[1/5] Loading Twitter dataset...")
    tw_train, tw_val = utils.load_twitter_data()

    audit["twitter_train"] = inspect_dataset(tw_train, "Twitter Training", config.TWITTER_CLASSES)
    audit["twitter_val"]   = inspect_dataset(tw_val,   "Twitter Validation", config.TWITTER_CLASSES)
    audit["twitter_train"]["duplicate_check"] = exact_duplicate_check(tw_train)
    audit["twitter_val"]["duplicate_check"]   = exact_duplicate_check(tw_val)

    # Check overlap between Twitter train and val
    tw_train_set = set(tw_train["text"].str.strip().str.lower())
    tw_val_texts = tw_val["text"].str.strip().str.lower()
    tw_overlap = int(tw_val_texts.isin(tw_train_set).sum())
    audit["twitter_train_val_overlap"] = {
        "exact_overlap_in_val": tw_overlap,
        "rate": round(tw_overlap / len(tw_val), 4),
    }
    print(f"  Twitter train→val exact overlap: {tw_overlap} rows")

    # ── Mental Health ─────────────────────────────────────────────────────────
    print("\n[2/5] Loading Mental Health dataset...")
    mh_df = utils.load_mental_health_raw()
    audit["mental_health"] = inspect_dataset(mh_df, "Mental Health", config.MH_CLASSES)
    audit["mental_health"]["duplicate_check"] = exact_duplicate_check(mh_df)

    # Remove exact duplicate texts before splitting
    mh_before = len(mh_df)
    mh_df = mh_df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    mh_after = len(mh_df)
    audit["mental_health"]["dedup_removed"] = mh_before - mh_after
    print(f"  Removed {mh_before - mh_after:,} exact duplicate texts.")

    # ── Create splits ─────────────────────────────────────────────────────────
    print("\n[3/5] Creating train/val/test splits...")
    train_df, val_df, test_df = utils.create_mental_health_splits(mh_df)
    audit["splits"] = {
        "train": len(train_df),
        "val":   len(val_df),
        "test":  len(test_df),
    }

    # ── Leakage check across splits ────────────────────────────────────────────
    print("\n[4/5] Checking for leakage between train and test...")
    audit["leakage_check"] = cross_split_leakage_check(train_df, test_df, threshold=0.90)

    # ── TF-IDF top features per class ─────────────────────────────────────────
    print("\n[5/5] Computing top TF-IDF features per class (leakage indicator)...")
    audit["top_tfidf_mh"] = top_tfidf_features_per_class(mh_df, n_top=15)

    # ── Save and report ───────────────────────────────────────────────────────
    audit["elapsed_s"] = round(time.time() - t0, 1)
    out_path = config.AUDIT_FILE
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(audit, f, indent=2, default=utils._json_serialise)
    print(f"\n  Full audit saved → {out_path.relative_to(config.ROOT)}")

    print_audit_report(audit)

    print("="*60)
    print("  Audit complete. Inspect audit_results.json if you see")
    print("  the leakage warning above before running script 01.")
    print("="*60)


if __name__ == "__main__":
    main()
