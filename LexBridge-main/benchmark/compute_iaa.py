"""Inter-Annotator Agreement (IAA) calculation for LexBridge human annotation sheets.

Computes pairwise Cohen's κ across annotator pairs for each gold label field.
Only runs on human-completed sheets (blank sheets will report 0 completed rows).

Usage:
    # After human annotators have filled in the blank sheets (2 or 3 files):
    python benchmark/compute_iaa.py \\
        path/to/filled_sheet_A.csv \\
        path/to/filled_sheet_B.csv \\
        path/to/filled_sheet_C.csv

    # Single file with two annotator columns:
    python benchmark/compute_iaa.py path/to/two_annotators.csv \\
        --cols annotator_1 annotator_2

    # Save JSON report:
    python benchmark/compute_iaa.py A.csv B.csv C.csv --out results/iaa_report.json
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lexbridge.eval.agreement import cohen_kappa, pairwise_kappa  # noqa: E402

# Fields annotators fill in that we evaluate for agreement
GOLD_FIELDS = ["gold_tag", "gold_governing", "gold_section"]


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _percent_agree(a: list[str], b: list[str]) -> float:
    if not a:
        return 0.0
    return sum(x == y for x, y in zip(a, b)) / len(a)


def _build_label_map_from_files(
    filepaths: list[str], field: str
) -> tuple[dict[str, list[str]], int]:
    """Join multiple annotation sheets on qid for a given field."""
    readers = [_read(fp) for fp in filepaths]
    per_file = [{r["qid"]: r.get(field, "") for r in rdr} for rdr in readers]
    common = sorted(set(per_file[0]).intersection(*[set(pf) for pf in per_file[1:]]))
    # Only keep rows where ALL annotators have provided a non-blank label
    filled = [q for q in common if all(pf.get(q, "").strip() for pf in per_file)]
    if not filled:
        return {}, 0
    names = [chr(ord("A") + i) for i in range(len(filepaths))]
    label_map = {name: [pf[q] for q in filled] for name, pf in zip(names, per_file)}
    return label_map, len(filled)


def _build_label_map_from_cols(
    rows: list[dict], cols: list[str]
) -> tuple[dict[str, list[str]], int]:
    """Extract label columns from a single merged CSV."""
    filled = [r for r in rows if all(r.get(c, "").strip() for c in cols)]
    if not filled:
        return {}, 0
    label_map = {c: [r[c] for r in filled] for c in cols}
    return label_map, len(filled)


def compute_single_file_report(filepath: str, cols: list[str], field_name: str = "custom") -> dict:
    """Compute pairwise κ from columns in a single merged CSV file."""
    rows = _read(filepath)
    label_map, n = _build_label_map_from_cols(rows, cols)
    if n == 0:
        return {"fields": {field_name: {"n": 0, "note": "no filled rows found"}}, "overall_macro_avg": None, "n": 0, "pairs": {}}

    kappas = pairwise_kappa(label_map)
    names = list(label_map.keys())
    pairs_detail: dict = {}
    for i, j in itertools.combinations(range(len(names)), 2):
        na, nb = names[i], names[j]
        pair = f"{na}-{nb}"
        pct = _percent_agree(label_map[na], label_map[nb])
        k = kappas[pair]
        pairs_detail[pair] = {
            "percent_agree": round(pct, 4),
            "percent_agreement": round(pct, 4),
            "kappa": round(k, 4),
            "interpretation": _kappa_band(k),
        }

    macro = kappas.get("macro_avg", 0.0)
    field_data = {
        "n": n,
        "annotators": names,
        "pairs": pairs_detail,
        "macro_avg_kappa": round(macro, 4),
    }
    return {
        "n": n,
        "pairs": pairs_detail,
        "macro_avg_kappa": round(macro, 4),
        "fields": {field_name: field_data},
        "overall_macro_avg": round(macro, 4),
    }


def _kappa_band(k: float) -> str:
    """Landis & Koch (1977) interpretation band."""
    if k < 0:
        return "poor (< 0)"
    elif k < 0.20:
        return "slight"
    elif k < 0.40:
        return "fair"
    elif k < 0.60:
        return "moderate"
    elif k < 0.80:
        return "substantial"
    else:
        return "almost perfect"


def compute_report(
    filepaths: list[str] | None = None,
    cols: list[str] | None = None,
    fields: list[str] | None = None,
) -> dict:
    """Compute pairwise κ for each gold field. Returns a JSON-serialisable report dict."""
    fields = fields or GOLD_FIELDS
    report: dict = {"fields": {}, "overall_macro_avg": None}

    all_macros: list[float] = []

    for field in fields:
        if filepaths:
            label_map, n = _build_label_map_from_files(filepaths, field)
        else:
            raise ValueError("Must supply filepaths or (rows + cols)")

        if n == 0:
            report["fields"][field] = {"n": 0, "note": "no filled rows found — skipping"}
            continue

        kappas = pairwise_kappa(label_map)
        names = list(label_map.keys())
        pairs_detail: dict = {}

        for i, j in itertools.combinations(range(len(names)), 2):
            na, nb = names[i], names[j]
            pair = f"{na}-{nb}"
            pct = _percent_agree(label_map[na], label_map[nb])
            k = kappas[pair]
            pairs_detail[pair] = {
                "percent_agreement": round(pct, 4),
                "kappa": round(k, 4),
                "interpretation": _kappa_band(k),
            }

        macro = kappas.get("macro_avg", 0.0)
        all_macros.append(macro)
        report["fields"][field] = {
            "n": n,
            "annotators": names,
            "pairs": pairs_detail,
            "macro_avg_kappa": round(macro, 4),
        }

    if all_macros:
        report["overall_macro_avg"] = round(sum(all_macros) / len(all_macros), 4)

    return report


def print_report(report: dict) -> None:
    print("\n" + "=" * 60)
    print("  LexBridge Inter-Annotator Agreement Report")
    print("=" * 60)

    for field, data in report["fields"].items():
        print(f"\n── Field: {field} ──")
        if "note" in data:
            print(f"   {data['note']}")
            continue
        print(f"   Annotators: {', '.join(data['annotators'])}  |  n = {data['n']}")
        print(f"   {'Pair':<10} {'% Agree':>10} {'κ':>8}  Interpretation")
        print("   " + "-" * 50)
        for pair, vals in data["pairs"].items():
            print(f"   {pair:<10} {vals['percent_agreement']:>10.3f} {vals['kappa']:>8.3f}  {vals['interpretation']}")
        print(f"   {'macro avg κ':<10} {'':>10} {data['macro_avg_kappa']:>8.3f}")

    print("\n" + "=" * 60)
    oma = report.get("overall_macro_avg")
    if oma is not None:
        print(f"  Overall macro-average κ (all fields): {oma:.3f}  [{_kappa_band(oma)}]")
    print("=" * 60 + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="LexBridge IAA report (Cohen's κ, all gold fields)")
    ap.add_argument("files", nargs="+",
                    help="2 or 3 filled annotation CSVs, or 1 merged CSV with --cols")
    ap.add_argument("--cols", nargs="+", default=None,
                    help="Annotator column names when using a single merged file")
    ap.add_argument("--fields", nargs="+", default=GOLD_FIELDS,
                    help=f"Gold fields to evaluate (default: {' '.join(GOLD_FIELDS)})")
    ap.add_argument("--out", default=None,
                    help="Optional path to write JSON report (e.g. results/iaa_report.json)")
    a = ap.parse_args(argv)

    if len(a.files) == 1 and a.cols:
        report = compute_single_file_report(a.files[0], a.cols, field_name=a.fields[0] if a.fields else "custom")
    elif len(a.files) in (2, 3):
        report = compute_report(filepaths=a.files, fields=a.fields)
        total_filled = sum(data.get("n", 0) for data in report.get("fields", {}).values() if isinstance(data, dict))
        if total_filled == 0:
            print("\n" + "=" * 60)
            print("  NOTICE: The provided annotation sheets are currently BLANK.")
            print("  Human annotators have not yet completed and filled in the")
            print("  gold columns (gold_section, gold_governing, gold_tag).")
            print("  IAA (Cohen's κ) can only be computed once annotations are completed.")
            print("=" * 60 + "\n")
            return report
    else:
        ap.error("Provide 2 or 3 annotation sheet CSVs, or 1 merged CSV with --cols.")

    print_report(report)

    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"JSON report written → {out_path}")

    return report


if __name__ == "__main__":
    main()
