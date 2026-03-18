#!/usr/bin/env python3
"""
Recompute core summary metrics from raw result artifacts.

Outputs (overwritten in results/):
- auc_snr_metric.csv
- critical_snr_thresholds.csv
- degradation_rate_noisy_transition.csv
- kendall_tau_dataset_matrix.csv

Design choices for fairness/justification:
1) Prefer structured per-seed CSV files when available.
2) Fallback to TXT report parsing where CSV coverage is missing.
3) For mixed seed coverage, aggregate by simple mean per SNR per model.
4) ECE is not used in these four metrics (accuracy-vs-SNR only by definition).
5) Clean condition is mapped to (max_nonclean_snr + clean_gap_db), with clean_gap_db=5.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent

DATASET_DRONERF = "DroneRF"
DATASET_GENESYS = "Genesys"
DATASET_VTI = "VTI Droneset"
DATASET_NOISY = "Noisy DroneRF"

DATASET_ORDER = [DATASET_DRONERF, DATASET_GENESYS, DATASET_VTI, DATASET_NOISY]

MODEL_ALIASES = {
    "vgg16_bn": "VGG16-BN",
    "vgg16-bn": "VGG16-BN",
    "mobilenetv3": "MobileNetV3-Large",
    "mobilenetv3_large": "MobileNetV3-Large",
    "mobilenetv3-large": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
    "efficientnet-b0": "EfficientNet-B0",
    "vit_small": "ViT-Small",
    "vit-small": "ViT-Small",
    "vit_small_patch16_224": "ViT-Small",
    "swin_tiny": "Swin-Tiny",
    "swin-tiny": "Swin-Tiny",
    "swin_tiny_patch4_window7_224": "Swin-Tiny",
    "xception": "Xception",
    "vim": "Vision Mamba",
    "vismamba": "Vision Mamba",
    "vision mamba": "Vision Mamba",
    "vision_mamba": "Vision Mamba",
    "hybrid": "Hybrid CNN-ViM",
    "hybrid cnn-vim": "Hybrid CNN-ViM",
}

VTI_TABLE_MODELS = [
    "MobileNetV3-Large",
    "EfficientNet-B0",
    "VGG16-BN",
    "Hybrid CNN-ViM",
    "ViT-Small",
    "Swin-Tiny",
    "Xception",
    "Vision Mamba",
]


def canon_model(name: str) -> str:
    k = name.strip().lower().replace("_", "-")
    return MODEL_ALIASES.get(k, name.strip())


def canon_snr_label(raw: str) -> str:
    s = str(raw).strip().lower()
    s = s.replace("db", "").strip()
    if s in {"clean", "clean condition"}:
        return "clean"
    if s in {"100", "100.0", "999", "999.0"}:
        return "clean"
    if s.startswith("+"):
        s = s[1:]
    try:
        # Canonical integer formatting for values like -05, 0.0, 20.0
        v = float(s)
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.3f}".rstrip("0").rstrip(".")
    except ValueError:
        return s


def snr_label_to_numeric(label: str, max_nonclean: float, clean_gap_db: float = 5.0) -> float:
    if label == "clean":
        return max_nonclean + clean_gap_db
    return float(label)


def ffloat(x: object) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip().replace("%", "")
    if s == "" or s.lower() in {"na", "nan", "none"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class CurveStore:
    def __init__(self) -> None:
        self.values: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
        self.sources: Dict[Tuple[str, str], set[str]] = defaultdict(set)

    def add(self, dataset: str, model: str, snr_label: str, acc_percent: float, source: str) -> None:
        key = (dataset, model, snr_label)
        self.values[key].append(acc_percent)
        self.sources[(dataset, model)].add(source)

    def has_model(self, dataset: str, model: str) -> bool:
        for (d, m, _), vals in self.values.items():
            if d == dataset and m == model and vals:
                return True
        return False

    def aggregate(self) -> Dict[Tuple[str, str], Dict[str, float]]:
        out: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(dict)
        for (dataset, model, snr_label), vals in self.values.items():
            if vals:
                out[(dataset, model)][snr_label] = sum(vals) / len(vals)
        return out


# ----------------------------
# Ingestion: structured CSV
# ----------------------------
def ingest_structured_csv(store: CurveStore) -> None:
    # DroneRF multiseed curves
    for rel, model_fixed in [
        ("dronerf/HYBRID_combined_snr_42_123_7.csv", "Hybrid CNN-ViM"),
        ("dronerf/xception_snr_all_seeds_42_123_7.csv", "Xception"),
    ]:
        p = ROOT / rel
        if not p.exists():
            continue
        rows = read_csv(p)
        for r in rows:
            snr = canon_snr_label(r.get("snr", ""))
            acc = ffloat(r.get("acc"))
            if acc is None:
                continue
            store.add(DATASET_DRONERF, model_fixed, snr, acc, f"csv:{rel}")

    # Genesys multiseed aggregated curves for six pretrained models
    p = ROOT / "genesys/per_snr_accuracy.csv"
    if p.exists():
        rows = read_csv(p)
        for r in rows:
            model = canon_model(r.get("model", ""))
            snr = canon_snr_label(r.get("snr_db", ""))
            acc = ffloat(r.get("acc_mean"))
            if acc is None:
                continue
            # per_snr_accuracy is in [0,1]
            store.add(DATASET_GENESYS, model, snr, 100.0 * acc, "csv:genesys/per_snr_accuracy.csv")

    # Genesys hybrid per-seed curve
    p = ROOT / "genesys/HYBRID_metrics_by_seed_by_snr.csv"
    if p.exists():
        rows = read_csv(p)
        for r in rows:
            snr = canon_snr_label(r.get("snr", ""))
            acc = ffloat(r.get("acc"))
            if acc is None:
                continue
            store.add(DATASET_GENESYS, "Hybrid CNN-ViM", snr, acc, "csv:genesys/HYBRID_metrics_by_seed_by_snr.csv")


# ----------------------------
# Ingestion: TXT fallback
# ----------------------------
def ingest_vti_txt(store: CurveStore) -> None:
    p = ROOT / "vti/VTIDRONESETMODELEVALUATION.txt"
    if not p.exists():
        return

    txt = p.read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()

    table_started = False
    for ln in lines:
        if "SNR         Metric" in ln:
            table_started = True
            continue
        if table_started and "TABLE 2:" in ln:
            break
        if not table_started:
            continue

        m = re.match(r"\s*([+\-]?\d+|clean)\s*dB\s+Acc%\s+(.+)$", ln, flags=re.IGNORECASE)
        if not m:
            m = re.match(r"\s*clean\s+Acc%\s+(.+)$", ln, flags=re.IGNORECASE)
            if not m:
                continue
            snr_label = "clean"
            values_blob = m.group(1)
        else:
            snr_raw = m.group(1)
            snr_label = canon_snr_label(snr_raw)
            values_blob = m.group(2)

        nums = [ffloat(x) for x in re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", values_blob)]
        nums = [x for x in nums if x is not None]
        if len(nums) < len(VTI_TABLE_MODELS):
            continue

        for model, acc in zip(VTI_TABLE_MODELS, nums[: len(VTI_TABLE_MODELS)]):
            store.add(DATASET_VTI, model, snr_label, acc, "txt:vti/VTIDRONESETMODELEVALUATION.txt")


def ingest_dronerf_txt(store: CurveStore) -> None:
    # Seed-42 all-model fallback
    p = ROOT / "dronerf/DRONERFMODELEVALUATION.txt"
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        lines = txt.splitlines()

        snr_label = None
        row_re = re.compile(
            r"^\s*(Hybrid CNN-ViM|Xception|ViT-Small|Swin-Tiny|VGG16-BN|MobileNetV3-Large|EfficientNet-B0|Vision Mamba)\s+([0-9]+\.?[0-9]*)"
        )

        for ln in lines:
            h = re.search(r"SNR\s*=\s*(0|5|10|15|20)\s*dB", ln, flags=re.IGNORECASE)
            if h:
                snr_label = canon_snr_label(h.group(1))
                continue
            if re.search(r"SNR\s*=\s*clean", ln, flags=re.IGNORECASE):
                snr_label = "clean"
                continue
            if snr_label is None:
                continue

            m = row_re.match(ln)
            if not m:
                continue
            model = canon_model(m.group(1))
            acc = ffloat(m.group(2))
            if acc is None:
                continue

            # Only use this if a richer multi-seed source is absent for this model.
            if model in {"Hybrid CNN-ViM", "Xception", "Vision Mamba"} and store.has_model(DATASET_DRONERF, model):
                continue
            store.add(DATASET_DRONERF, model, snr_label, acc, "txt:dronerf/DRONERFMODELEVALUATION.txt")

    # Vision Mamba multiseed from dedicated TXT
    p = ROOT / "dronerf/MULTIseedViM.txt"
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for ln in txt.splitlines():
            m = re.match(r"\s*(\d+)\s+(0 dB|5 dB|10 dB|15 dB|20 dB|clean)\s+\d+\s+([0-9]+\.?[0-9]*)", ln)
            if not m:
                continue
            snr_label = canon_snr_label(m.group(2))
            acc = ffloat(m.group(3))
            if acc is None:
                continue
            store.add(DATASET_DRONERF, "Vision Mamba", snr_label, acc, "txt:dronerf/MULTIseedViM.txt")


def ingest_noisy_txt(store: CurveStore) -> None:
    p = ROOT / "noisy/NOISYDRONERFMODELEVALUATION.txt"
    if not p.exists():
        return
    txt = p.read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()

    snr_label = None
    row_re = re.compile(
        r"^\s*(VGG16-BN|Xception|Swin-Tiny|EfficientNet-B0|ViT-Small|MobileNetV3-Large|Hybrid CNN-ViM|Vision Mamba)\s+\d+\s+([0-9]+\.?[0-9]*)"
    )

    for ln in lines:
        h = re.match(r"---\s*SNR\s*=\s*([+\-]?\d+)\s*dB\s*---", ln)
        if h:
            snr_label = canon_snr_label(h.group(1))
            continue
        if snr_label is None:
            continue

        m = row_re.match(ln)
        if not m:
            continue
        model = canon_model(m.group(1))
        acc = ffloat(m.group(2))
        if acc is None:
            continue
        store.add(DATASET_NOISY, model, snr_label, acc, "txt:noisy/NOISYDRONERFMODELEVALUATION.txt")


def ingest_genesys_txt(store: CurveStore) -> None:
    p = ROOT / "genesys/GENESYSMODELEVALUATIONRESULTS.txt"
    if not p.exists():
        return

    txt = p.read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()

    model = None
    pending_model = None
    model_hdr_map = {
        "XCEPTION": "Xception",
        "HYBRID": "Hybrid CNN-ViM",
        "VIT_SMALL_PATCH16_224": "ViT-Small",
        "SWIN_TINY_PATCH4_WINDOW7_224": "Swin-Tiny",
        "VISION MAMBA": "Vision Mamba",
    }

    # Parse only the top SNR ROBUSTNESS blocks to avoid duplicate analysis sections.
    in_primary_snr_block = False
    for ln in lines:
        for k, v in model_hdr_map.items():
            if ln.strip().upper() == k:
                pending_model = v
                break

        if "SNR ROBUSTNESS" in ln and "TEST" in ln:
            in_primary_snr_block = True
            model = None
            for k, v in model_hdr_map.items():
                if k in ln.upper():
                    model = v
                    break
            if model is None:
                model = pending_model
            continue

        if in_primary_snr_block and re.match(r"\s*=+\s*$", ln):
            # block separator, keep parsing
            continue

        if in_primary_snr_block and model and re.search(r"\bBest Val Acc\b|\bFinal best val acc\b", ln, flags=re.IGNORECASE):
            in_primary_snr_block = False
            model = None
            continue

        if not (in_primary_snr_block and model):
            continue

        m = re.match(r"\s*(0|5|10|15|20|clean)\s*dB?\s+\d+\s+Acc=\s*([0-9]+\.?[0-9]*)%", ln, flags=re.IGNORECASE)
        if not m:
            m = re.match(r"\s*(clean)\s+\d+\s+Acc=\s*([0-9]+\.?[0-9]*)%", ln, flags=re.IGNORECASE)
        if not m:
            continue

        snr_label = canon_snr_label(m.group(1))
        acc = ffloat(m.group(2))
        if acc is None:
            continue

        # Keep TXT as fallback: skip if model already has structured coverage.
        if model in {
            "VGG16-BN",
            "MobileNetV3-Large",
            "EfficientNet-B0",
            "ViT-Small",
            "Swin-Tiny",
            "Xception",
            "Hybrid CNN-ViM",
        } and store.has_model(DATASET_GENESYS, model):
            continue
        store.add(DATASET_GENESYS, model, snr_label, acc, "txt:genesys/GENESYSMODELEVALUATIONRESULTS.txt")


# ----------------------------
# Metrics
# ----------------------------
def compute_auc(curve: Dict[str, float]) -> Tuple[float, float, float, float, int]:
    # curve: snr_label -> acc_percent
    nonclean = [float(k) for k in curve.keys() if k != "clean"]
    max_nonclean = max(nonclean) if nonclean else 20.0

    pts = []
    for s_label, acc in curve.items():
        s_num = snr_label_to_numeric(s_label, max_nonclean=max_nonclean, clean_gap_db=5.0)
        pts.append((s_num, acc))
    pts.sort(key=lambda t: t[0])

    if len(pts) < 2:
        x = pts[0][0] if pts else 0.0
        return (0.0, x, x, 0.0, len(pts))

    auc = 0.0
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        auc += (x2 - x1) * (y1 + y2) * 0.5

    snr_min = pts[0][0]
    snr_max = pts[-1][0]
    denom = max(1e-12, (snr_max - snr_min) * 100.0)
    norm01 = auc / denom
    normpct = 100.0 * norm01
    return (auc, snr_min, snr_max, normpct, len(pts))


def interpolate_threshold(curve: Dict[str, float], threshold: float) -> Optional[float]:
    nonclean = [float(k) for k in curve.keys() if k != "clean"]
    max_nonclean = max(nonclean) if nonclean else 20.0

    pts = []
    for s_label, acc in curve.items():
        s_num = snr_label_to_numeric(s_label, max_nonclean=max_nonclean, clean_gap_db=5.0)
        pts.append((s_num, acc))
    pts.sort(key=lambda t: t[0])

    if not pts:
        return None
    if pts[0][1] >= threshold:
        return pts[0][0]

    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if y1 < threshold <= y2:
            if abs(y2 - y1) < 1e-12:
                return x2
            t = (threshold - y1) / (y2 - y1)
            return x1 + t * (x2 - x1)
    return None


def kendall_tau_b(scores_a: Dict[str, float], scores_b: Dict[str, float]) -> float:
    common = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    n = len(common)
    if n < 2:
        return 0.0

    c = d = t_a = t_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            ai, aj = scores_a[common[i]], scores_a[common[j]]
            bi, bj = scores_b[common[i]], scores_b[common[j]]
            da = ai - aj
            db = bi - bj
            if abs(da) < 1e-12 and abs(db) < 1e-12:
                continue
            if abs(da) < 1e-12:
                t_a += 1
                continue
            if abs(db) < 1e-12:
                t_b += 1
                continue
            if da * db > 0:
                c += 1
            else:
                d += 1

    denom = math.sqrt((c + d + t_a) * (c + d + t_b))
    if denom < 1e-12:
        return 0.0
    return (c - d) / denom


# ----------------------------
# Output writers
# ----------------------------
def write_auc(curves: Dict[Tuple[str, str], Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    out_path = ROOT / "auc_snr_metric.csv"
    rows = []
    scores_by_dataset: Dict[str, Dict[str, float]] = defaultdict(dict)

    for (dataset, model), curve in sorted(curves.items()):
        auc, snr_min, snr_max, normpct, n_points = compute_auc(curve)
        status = "ok" if n_points >= 2 else "insufficient_points"
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "auc": f"{auc:.6f}",
                "snr_min": f"{snr_min:.3f}",
                "snr_max": f"{snr_max:.3f}",
                "normalized_auc_percent": f"{normpct:.6f}",
                "normalized_auc_0to1": f"{normpct/100.0:.6f}",
                "n_points": str(n_points),
                "status": status,
            }
        )
        if status == "ok":
            scores_by_dataset[dataset][model] = normpct

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "dataset",
                "model",
                "auc",
                "snr_min",
                "snr_max",
                "normalized_auc_percent",
                "normalized_auc_0to1",
                "n_points",
                "status",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    return scores_by_dataset


def write_critical_thresholds(curves: Dict[Tuple[str, str], Dict[str, float]]) -> None:
    out_path = ROOT / "critical_snr_thresholds.csv"
    rows = []

    for (dataset, model), curve in sorted(curves.items()):
        s90 = interpolate_threshold(curve, 90.0)
        s95 = interpolate_threshold(curve, 95.0)
        rows.append(
            {
                "dataset": dataset,
                "model": model,
                "snr_at_90": "NA" if s90 is None else f"{s90:.3f}",
                "snr_at_95": "NA" if s95 is None else f"{s95:.3f}",
                "n_points": str(len(curve)),
            }
        )

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "model", "snr_at_90", "snr_at_95", "n_points"])
        w.writeheader()
        w.writerows(rows)


def write_degradation_noisy(curves: Dict[Tuple[str, str], Dict[str, float]]) -> None:
    out_path = ROOT / "degradation_rate_noisy_transition.csv"
    rows = []

    for (dataset, model), curve in sorted(curves.items()):
        if dataset != DATASET_NOISY:
            continue
        a20 = curve.get("-20")
        a12 = curve.get("-12")
        if a20 is None or a12 is None:
            rows.append(
                {
                    "model": model,
                    "acc_at_-20": "NA",
                    "acc_at_-12": "NA",
                    "delta_acc_pp": "NA",
                    "delta_acc_per_db": "NA",
                    "status": "missing_-20_or_-12",
                }
            )
            continue

        delta = a12 - a20
        rows.append(
            {
                "model": model,
                "acc_at_-20": f"{a20:.3f}",
                "acc_at_-12": f"{a12:.3f}",
                "delta_acc_pp": f"{delta:.3f}",
                "delta_acc_per_db": f"{(delta / 8.0):.4f}",
                "status": "ok",
            }
        )

    # Sort by degradation rate descending where available
    def sort_key(r: Dict[str, str]) -> float:
        v = ffloat(r.get("delta_acc_per_db"))
        return -1e9 if v is None else v

    rows.sort(key=sort_key, reverse=True)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["model", "acc_at_-20", "acc_at_-12", "delta_acc_pp", "delta_acc_per_db", "status"],
        )
        w.writeheader()
        w.writerows(rows)


def write_kendall_matrix(scores_by_dataset: Dict[str, Dict[str, float]]) -> None:
    out_path = ROOT / "kendall_tau_dataset_matrix.csv"

    matrix = {}
    for d1 in DATASET_ORDER:
        matrix[d1] = {}
        for d2 in DATASET_ORDER:
            if d1 == d2:
                tau = 1.0
            else:
                tau = kendall_tau_b(scores_by_dataset.get(d1, {}), scores_by_dataset.get(d2, {}))
            matrix[d1][d2] = tau

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = ["dataset"] + DATASET_ORDER
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for d in DATASET_ORDER:
            row = {"dataset": d}
            for c in DATASET_ORDER:
                row[c] = f"{matrix[d][c]:.4f}"
            w.writerow(row)


def main() -> None:
    store = CurveStore()

    ingest_structured_csv(store)
    ingest_vti_txt(store)
    ingest_dronerf_txt(store)
    ingest_noisy_txt(store)
    ingest_genesys_txt(store)

    curves = store.aggregate()

    scores_by_dataset = write_auc(curves)
    write_critical_thresholds(curves)
    write_degradation_noisy(curves)
    write_kendall_matrix(scores_by_dataset)

    # Lightweight run summary
    print("Recomputed files:")
    print("- auc_snr_metric.csv")
    print("- critical_snr_thresholds.csv")
    print("- degradation_rate_noisy_transition.csv")
    print("- kendall_tau_dataset_matrix.csv")

    print("\nCoverage summary (dataset/model curves):")
    by_ds = defaultdict(int)
    for (ds, _m), curve in curves.items():
        if len(curve) >= 2:
            by_ds[ds] += 1
    for ds in DATASET_ORDER:
        print(f"- {ds}: {by_ds.get(ds, 0)} models with >=2 SNR points")


if __name__ == "__main__":
    main()
