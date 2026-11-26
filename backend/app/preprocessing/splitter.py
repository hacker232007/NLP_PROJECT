"""
Reproducible, Leakage-Free Dataset Splitting Utility for TruthLens AI.

Supports:
- Configurable train / val / test split ratios (default 70:15:15)
- Stratified allocation across binary classes (REAL / FAKE) where applicable
- Configurable random seed for deterministic reproducibility
- Leakage prevention via connected-component grouping across:
  * source_group / identity / video ID
  * exact and near-duplicate content hashes (sha256, normalized signature)
  * paired multimodal record keys (pair_key) so text+image pairs never split apart
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import random
import re
from typing import Any


@dataclass
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    stratify: bool = True
    group_by_duplicates: bool = True

    def validate(self) -> None:
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(r < 0.0 or r > 1.0 for r in ratios):
            raise ValueError("Split ratios must be between 0.0 and 1.0.")
        total = sum(ratios)
        if abs(total - 1.0) > 0.02:
            raise ValueError(f"Train/Val/Test split ratios must sum to 1.0 (got {total:.3f}).")
        if self.train_ratio <= 0.0:
            raise ValueError("Training split ratio must be greater than 0.")


def compute_near_duplicate_signature(text: str) -> str:
    """Compute a normalized alphanumeric signature to catch near-duplicate text variations."""
    normalized = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:24]


def _group_records_leakage_free(
    records: list[dict[str, Any]],
    group_by_duplicates: bool = True,
) -> list[list[dict[str, Any]]]:
    """
    Use Union-Find so records sharing source_group, pair_key, sha256, or near-duplicate signature
    are bound into the same atomic bucket before split assignment.
    """
    n = len(records)
    if n == 0:
        return []

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_tokens: dict[str, int] = {}
    for idx, rec in enumerate(records):
        keys: list[str] = []
        sg = str(rec.get("source_group") or "").strip()
        if sg:
            keys.append(f"grp:{sg}")
        pk = str(rec.get("pair_key") or "").strip()
        if pk:
            keys.append(f"pair:{pk}")
        if group_by_duplicates:
            for field in ("sha256", "text_sha256", "image_sha256", "near_dup_sig"):
                val = str(rec.get(field) or "").strip()
                if val:
                    keys.append(f"{field}:{val}")

        for token in keys:
            if token in seen_tokens:
                union(idx, seen_tokens[token])
            else:
                seen_tokens[token] = idx

    buckets_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        buckets_map[find(idx)].append(rec)

    # Sort deterministically by sample_id / group for seed stability across runs
    buckets: list[list[dict[str, Any]]] = []
    for root in sorted(buckets_map.keys()):
        bucket = sorted(buckets_map[root], key=lambda x: str(x.get("sample_id") or ""))
        buckets.append(bucket)
    return buckets


def _bucket_majority_label(bucket: list[dict[str, Any]]) -> str:
    counts = Counter(str(r.get("label") or "REAL").upper() for r in bucket)
    return counts.most_common(1)[0][0]


def assign_stratified_group_splits(
    records: list[dict[str, Any]],
    config: SplitConfig | None = None,
) -> list[dict[str, Any]]:
    """
    Assign 'train', 'val', or 'test' to each record in-place while guaranteeing:
    - Zero source_group, duplicate, or multimodal pair leakage across splits
    - Stratified class proportions when config.stratify=True
    - Reproducibility controlled by config.random_seed
    """
    cfg = config or SplitConfig()
    cfg.validate()
    if not records:
        return records

    buckets = _group_records_leakage_free(records, group_by_duplicates=cfg.group_by_duplicates)
    rng = random.Random(cfg.random_seed)

    total = len(records)
    # Normalize ratios slightly in case of rounding
    ratio_sum = cfg.train_ratio + cfg.val_ratio + cfg.test_ratio
    tr_r = cfg.train_ratio / ratio_sum
    va_r = cfg.val_ratio / ratio_sum
    te_r = cfg.test_ratio / ratio_sum

    target_sizes = {
        "train": tr_r * total,
        "val": va_r * total,
        "test": te_r * total,
    }

    split_names = [s for s, r in (("train", tr_r), ("val", va_r), ("test", te_r)) if r > 0]
    if not split_names:
        split_names = ["train"]

    split_counts: dict[str, int] = {s: 0 for s in ("train", "val", "test")}
    split_class_counts: dict[str, dict[str, int]] = {
        s: {"REAL": 0, "FAKE": 0} for s in ("train", "val", "test")
    }

    if cfg.stratify:
        # Group buckets by majority label and shuffle independently so each class distributes proportionally
        by_label: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
        for b in buckets:
            by_label[_bucket_majority_label(b)].append(b)
        ordered_buckets: list[list[dict[str, Any]]] = []
        label_lists = []
        for lbl in sorted(by_label.keys()):
            lst = by_label[lbl]
            rng.shuffle(lst)
            label_lists.append(lst)
        # Interleave across classes so small datasets allocate balanced classes into val/test first
        max_len = max((len(l) for l in label_lists), default=0)
        for i in range(max_len):
            for lst in label_lists:
                if i < len(lst):
                    ordered_buckets.append(lst[i])
        total_by_label = Counter(str(r.get("label") or "REAL").upper() for r in records)
    else:
        ordered_buckets = list(buckets)
        rng.shuffle(ordered_buckets)
        total_by_label = Counter()

    ratio_map = {"train": tr_r, "val": va_r, "test": te_r}

    for bucket in ordered_buckets:
        b_size = len(bucket)
        b_label = _bucket_majority_label(bucket)

        def _deficit_score(s: str) -> tuple[float, float]:
            # Priority 1: per-class deficit if stratified; Priority 2: overall split deficit
            overall_def = (target_sizes[s] - split_counts[s]) / max(target_sizes[s], 1.0)
            if cfg.stratify and total_by_label.get(b_label, 0) > 0:
                class_target = ratio_map[s] * total_by_label[b_label]
                class_def = (class_target - split_class_counts[s].get(b_label, 0)) / max(class_target, 1.0)
                return (class_def, overall_def)
            return (overall_def, -b_size)

        chosen = max(split_names, key=_deficit_score)
        for item in bucket:
            item["split"] = chosen
            lbl = str(item.get("label") or b_label).upper()
            split_class_counts[chosen][lbl] = split_class_counts[chosen].get(lbl, 0) + 1
        split_counts[chosen] += b_size

    return records


def build_split_summary(
    records: list[dict[str, Any]],
    config: SplitConfig | None = None,
) -> dict[str, Any]:
    """Summarize split counts, class balance per split, and cross-split leakage checks."""
    cfg = config or SplitConfig()
    splits: dict[str, dict[str, int]] = {
        "train": {"total": 0, "REAL": 0, "FAKE": 0},
        "val": {"total": 0, "REAL": 0, "FAKE": 0},
        "test": {"total": 0, "REAL": 0, "FAKE": 0},
        "unassigned": {"total": 0, "REAL": 0, "FAKE": 0},
    }

    groups_by_split: dict[str, set[str]] = defaultdict(set)
    hashes_by_split: dict[str, set[str]] = defaultdict(set)
    pairs_by_split: dict[str, set[str]] = defaultdict(set)

    for rec in records:
        sp = str(rec.get("split") or "unassigned")
        if sp not in splits:
            sp = "unassigned"
        lbl = str(rec.get("label") or "").upper()
        splits[sp]["total"] += 1
        if lbl in ("REAL", "FAKE"):
            splits[sp][lbl] += 1

        if sp in ("train", "val", "test"):
            sg = str(rec.get("source_group") or "").strip()
            if sg:
                groups_by_split[sp].add(sg)
            for hf in ("sha256", "text_sha256", "image_sha256"):
                hv = str(rec.get(hf) or "").strip()
                if hv:
                    hashes_by_split[sp].add(f"{hf}:{hv}")
            pk = str(rec.get("pair_key") or "").strip()
            if pk:
                pairs_by_split[sp].add(pk)

    def _pairwise_overlap(mapping: dict[str, set[str]]) -> int:
        return (
            len(mapping["train"] & mapping["val"])
            + len(mapping["train"] & mapping["test"])
            + len(mapping["val"] & mapping["test"])
        )

    source_overlap = _pairwise_overlap(groups_by_split)
    dup_overlap = _pairwise_overlap(hashes_by_split)
    pair_overlap = _pairwise_overlap(pairs_by_split)

    return {
        "config": {
            "train_ratio": cfg.train_ratio,
            "val_ratio": cfg.val_ratio,
            "test_ratio": cfg.test_ratio,
            "random_seed": cfg.random_seed,
            "stratify": cfg.stratify,
            "group_by_duplicates": cfg.group_by_duplicates,
        },
        "splits": splits,
        "leakage_audit": {
            "source_group_overlap_count": source_overlap,
            "duplicate_hash_overlap_count": dup_overlap,
            "pair_split_mismatch_count": pair_overlap,
            "leak_free": (source_overlap == 0 and dup_overlap == 0 and pair_overlap == 0),
        },
    }
