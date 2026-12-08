"""
Select the smallest feature count in the contiguous one-SE region around the best model.

Example:
  python scripts/select_feature_count.py experiments/<suite> --metrics roc
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


METRIC_ALIASES = {
    "roc": "roc_auc",
    "roc_auc": "roc_auc",
    "pr": "pr_auc",
    "pr_auc": "pr_auc",
}


def parse_float(value: object, default: Optional[float] = None) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value: object, default: int = 0) -> int:
    parsed = parse_float(value)
    if parsed is None:
        return default
    return int(parsed)


def resolve_suite_path(value: str, root: Path) -> Path:
    path = Path(value)
    if path.exists():
        return path.resolve()

    direct = root / value
    if direct.exists():
        return direct.resolve()

    matches = [p for p in root.rglob(value) if p.is_dir()]
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        formatted = "\n".join(f"  {p}" for p in matches[:20])
        raise SystemExit(f"Suite name is ambiguous under {root}:\n{formatted}")

    raise SystemExit(f"Suite not found: {value} (searched current path and {root})")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def normalize_metric_names(metrics: Sequence[str]) -> List[str]:
    normalized = []
    for metric in metrics:
        key = metric.lower().strip()
        if key not in METRIC_ALIASES:
            allowed = ", ".join(sorted(METRIC_ALIASES))
            raise SystemExit(f"Unknown metric '{metric}'. Allowed: {allowed}")
        normalized.append(METRIC_ALIASES[key])
    return list(dict.fromkeys(normalized))


def load_aggregated_rows(path: Path) -> Tuple[str, List[Dict[str, object]]]:
    rows = []
    for row in read_csv(path):
        parsed = dict(row)
        parsed["k"] = parse_int(row.get("k"))
        parsed["n_valid_seeds"] = parse_int(row.get("n_valid_seeds"), parse_int(row.get("n_seeds"), 0))
        parsed["n_columns_used"] = parse_int(row.get("n_columns_used"))
        parsed["n_always_keep"] = parse_int(row.get("n_always_keep"))
        for metric in ("roc_auc", "pr_auc", "ba"):
            parsed[f"{metric}_mean"] = parse_float(row.get(f"{metric}_mean"))
            parsed[f"{metric}_std"] = parse_float(row.get(f"{metric}_std"), 0.0)
        rows.append(parsed)
    return "suite_ablation_selection_aggregated.csv", rows


def aggregate_summary_rows(path: Path) -> Tuple[str, List[Dict[str, object]]]:
    raw_rows = read_csv(path)
    groups: Dict[Tuple[str, int], List[Dict[str, str]]] = defaultdict(list)
    for row in raw_rows:
        base_id = row.get("base_id") or "__suite__"
        k = parse_int(row.get("k"))
        groups[(base_id, k)].append(row)

    rows: List[Dict[str, object]] = []
    for (base_id, k), group_rows in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1])):
        first = group_rows[0]
        parsed: Dict[str, object] = {
            "base_id": base_id,
            "axes_group": first.get("axes_group", ""),
            "feature_set": first.get("feature_set", ""),
            "target_set": first.get("target_set", ""),
            "model_set": first.get("model_set", ""),
            "ablation_mode": first.get("ablation_mode", ""),
            "ablation_id": first.get("ablation_id", ""),
            "k": k,
            "n_columns_used": parse_int(first.get("n_columns_used")),
            "n_always_keep": parse_int(first.get("n_always_keep")),
            "n_valid_seeds": len(group_rows),
            "val_ratio": first.get("val_ratio", ""),
            "columns_used": first.get("columns_used", ""),
            "experiment_id": first.get("experiment_id", ""),
        }

        for metric, source_col in (
            ("roc_auc", "roc_auc_sel"),
            ("pr_auc", "pr_auc_sel"),
            ("ba", "ba_sel"),
        ):
            values = [parse_float(row.get(source_col)) for row in group_rows]
            values = [value for value in values if value is not None]
            parsed[f"{metric}_mean"] = statistics.fmean(values) if values else None
            parsed[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        rows.append(parsed)

    return "suite_ablation_selection_summary.csv (aggregated on the fly)", rows


def load_rows(suite_path: Path, source: str) -> Tuple[str, List[Dict[str, object]]]:
    aggregated_path = suite_path / "suite_ablation_selection_aggregated.csv"
    summary_path = suite_path / "suite_ablation_selection_summary.csv"

    if source in ("auto", "aggregated") and aggregated_path.exists():
        return load_aggregated_rows(aggregated_path)

    if source == "aggregated":
        raise SystemExit(f"Missing required file: {aggregated_path}")

    if summary_path.exists():
        return aggregate_summary_rows(summary_path)

    raise SystemExit(
        "No selection-split summary found. Expected one of:\n"
        f"  {aggregated_path}\n"
        f"  {summary_path}"
    )


def group_by_base(rows: Iterable[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    grouped: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        if parse_int(row.get("n_valid_seeds")) <= 0:
            continue
        base_id = str(row.get("base_id") or "__suite__")
        grouped[base_id].append(row)
    return grouped


def row_metric(row: Dict[str, object], metric: str, suffix: str) -> float:
    value = parse_float(row.get(f"{metric}_{suffix}"))
    if value is None:
        raise ValueError(f"Missing {metric}_{suffix} for k={row.get('k')}")
    return value


def select_one_se(rows: List[Dict[str, object]], metric: str, alpha: float) -> Dict[str, object]:
    usable = [row for row in rows if parse_float(row.get(f"{metric}_mean")) is not None]
    if not usable:
        raise ValueError(f"No rows with metric: {metric}")

    best = max(usable, key=lambda row: row_metric(row, metric, "mean"))
    best_n = parse_int(best.get("n_valid_seeds"), 1)
    best_std = row_metric(best, metric, "std")
    best_se = best_std / math.sqrt(best_n) if best_n > 0 else 0.0
    threshold = row_metric(best, metric, "mean") - alpha * best_se

    eligible_by_k = {
        parse_int(row.get("k")): row
        for row in usable if row_metric(row, metric, "mean") >= threshold
    }
    low = high = parse_int(best.get("k"))
    while low - 1 in eligible_by_k:
        low -= 1
    while high + 1 in eligible_by_k:
        high += 1
    selected = eligible_by_k[low]

    selected_n = parse_int(selected.get("n_valid_seeds"), 1)
    selected_std = row_metric(selected, metric, "std")
    selected_se = selected_std / math.sqrt(selected_n) if selected_n > 0 else 0.0

    return {
        "metric": metric,
        "alpha": alpha,
        "best": best,
        "best_se": best_se,
        "threshold": threshold,
        "selected": selected,
        "selected_se": selected_se,
        "eligible_ks": list(range(low, high + 1)),
        "top_rows": sorted(usable, key=lambda row: row_metric(row, metric, "mean"), reverse=True),
    }


def format_float(value: object, digits: int = 6) -> str:
    parsed = parse_float(value)
    if parsed is None:
        return "NA"
    return f"{parsed:.{digits}f}"


def print_result(base_id: str, result: Dict[str, object], top: int) -> None:
    metric = str(result["metric"])
    best = result["best"]
    selected = result["selected"]
    eligible_ks = result["eligible_ks"]

    print(f"\n[{base_id}] {metric.upper()} 1-SE")
    print(
        "  Best: "
        f"k={best.get('k')} "
        f"mean={format_float(best.get(f'{metric}_mean'))} "
        f"std={format_float(best.get(f'{metric}_std'))} "
        f"se={format_float(result['best_se'])} "
        f"ablation_id={best.get('ablation_id')}"
    )
    print(f"  Threshold: {format_float(result['threshold'])}")
    print(
        "  Selected smallest k: "
        f"k={selected.get('k')} "
        f"mean={format_float(selected.get(f'{metric}_mean'))} "
        f"std={format_float(selected.get(f'{metric}_std'))} "
        f"se={format_float(result['selected_se'])} "
        f"ablation_id={selected.get('ablation_id')}"
    )
    print(
        "  Columns: "
        f"n_columns_used={selected.get('n_columns_used')} "
        f"n_always_keep={selected.get('n_always_keep')}"
    )
    print(f"  Contiguous eligible k range: {min(eligible_ks)}-{max(eligible_ks)} ({len(eligible_ks)} rows)")
    print(f"  Eligible ks: {','.join(map(str, eligible_ks))}")
    print(f"  Columns used: {selected.get('columns_used')}")

    if top > 0:
        print(f"  Top {top} by mean:")
        for row in result["top_rows"][:top]:
            n = parse_int(row.get("n_valid_seeds"), 1)
            std = row_metric(row, metric, "std")
            se = std / math.sqrt(n) if n > 0 else 0.0
            print(
                f"    k={parse_int(row.get('k')):>2} "
                f"mean={format_float(row.get(f'{metric}_mean'))} "
                f"std={format_float(std)} "
                f"se={format_float(se)} "
                f"ablation_id={row.get('ablation_id')}"
            )


def result_to_row(base_id: str, result: Dict[str, object]) -> Dict[str, object]:
    metric = str(result["metric"])
    best = result["best"]
    selected = result["selected"]
    return {
        "base_id": base_id,
        "metric": metric,
        "alpha": result["alpha"],
        "best_k": best.get("k"),
        "best_mean": best.get(f"{metric}_mean"),
        "best_std": best.get(f"{metric}_std"),
        "best_se": result["best_se"],
        "threshold": result["threshold"],
        "best_ablation_id": best.get("ablation_id"),
        "selected_k": selected.get("k"),
        "selected_mean": selected.get(f"{metric}_mean"),
        "selected_std": selected.get(f"{metric}_std"),
        "selected_se": result["selected_se"],
        "selected_ablation_id": selected.get("ablation_id"),
        "selected_n_columns_used": selected.get("n_columns_used"),
        "selected_n_always_keep": selected.get("n_always_keep"),
        "selected_n_valid_seeds": selected.get("n_valid_seeds"),
        "eligible_ks": "|".join(map(str, result["eligible_ks"])),
        "selected_columns_used": selected.get("columns_used"),
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select the smallest k in the contiguous alpha-SE region around the best validation score.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "suite",
        help="Suite directory path or suite directory name under --root, e.g. suite_20260419_174653_365",
    )
    parser.add_argument(
        "--root",
        default="experiments",
        help="Root directory used when suite is a name instead of a path. Default: experiments",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["roc", "pr"],
        help="Metrics to evaluate: roc, pr, roc_auc, pr_auc. Default: roc pr",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="SE multiplier. Use 1.0 for 1-SE, 2.0 for 2-SE. Default: 1.0",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "aggregated", "summary"],
        default="auto",
        help="Input source. auto prefers suite_ablation_selection_aggregated.csv. Default: auto",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="Number of top-k rows to print per metric. Use 0 to hide. Default: 10",
    )
    parser.add_argument(
        "--save",
        nargs="?",
        const="back_1se_selection.csv",
        default=None,
        help="Optionally save a CSV summary. With no value, writes back_1se_selection.csv in the suite folder.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = Path(args.root)
    suite_path = resolve_suite_path(args.suite, root)
    metrics = normalize_metric_names(args.metrics)

    source_name, rows = load_rows(suite_path, args.source)
    grouped = group_by_base(rows)
    if not grouped:
        raise SystemExit("No valid selection-split rows found.")

    print(f"Suite: {suite_path}")
    print(f"Source: {source_name}")
    print(f"Alpha: {args.alpha}")
    print("Note: k follows the selection summary. n_columns_used may include always-keep covariates.")

    save_rows: List[Dict[str, object]] = []
    for base_id, base_rows in sorted(grouped.items()):
        base_rows = sorted(base_rows, key=lambda row: parse_int(row.get("k")))
        for metric in metrics:
            result = select_one_se(base_rows, metric, args.alpha)
            print_result(base_id, result, args.top)
            save_rows.append(result_to_row(base_id, result))

    if args.save:
        save_path = Path(args.save)
        if not save_path.is_absolute():
            save_path = suite_path / save_path
        write_csv(save_path, save_rows)
        print(f"\nSaved: {save_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
