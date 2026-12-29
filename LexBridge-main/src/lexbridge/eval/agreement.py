"""Cohen's κ between two or three annotators.

Usage — two separate files:
    python -m lexbridge.eval.agreement a1.csv a2.csv --field gold_tag
    python -m lexbridge.eval.agreement a1.csv a2.csv a3.csv --field gold_tag

Usage — single file with annotator columns:
    python -m lexbridge.eval.agreement both.csv --cols annotator_1 annotator_2
    python -m lexbridge.eval.agreement all.csv  --cols annotator_1 annotator_2 annotator_3
"""
from __future__ import annotations

import argparse
import csv
import itertools
from collections import Counter


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Cohen's κ for two equal-length label lists."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def pairwise_kappa(labels: dict[str, list[str]]) -> dict[str, float]:
    """Compute all pairwise Cohen's κ for 2 or 3 annotators.

    Args:
        labels: mapping of annotator name → list of string labels (same length).

    Returns:
        dict with one key per pair (e.g. "A-B") plus "macro_avg".
    """
    names = list(labels.keys())
    results: dict[str, float] = {}
    for i, j in itertools.combinations(range(len(names)), 2):
        pair = f"{names[i]}-{names[j]}"
        results[pair] = cohen_kappa(labels[names[i]], labels[names[j]])
    if results:
        results["macro_avg"] = sum(v for k, v in results.items() if k != "macro_avg") / len(results)
    return results


def _read(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _percent_agree(a: list[str], b: list[str]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def _print_pairwise(label_map: dict[str, list[str]], n: int) -> float:
    """Print per-pair and macro-average κ. Returns macro_avg."""
    kappas = pairwise_kappa(label_map)
    names = list(label_map.keys())
    print(f"n={n} items, {len(names)} annotators")
    print(f"{'Pair':<14} {'Agreement':>10} {'Cohen κ':>10}")
    print("-" * 36)
    for i, j in itertools.combinations(range(len(names)), 2):
        na, nb = names[i], names[j]
        pair = f"{na}-{nb}"
        pct = _percent_agree(label_map[na], label_map[nb])
        k = kappas[pair]
        print(f"  {pair:<12} {pct:>10.3f} {k:>10.3f}")
    print("-" * 36)
    macro = kappas.get("macro_avg", 0.0)
    print(f"  {'macro_avg':<12} {'':>10} {macro:>10.3f}")
    return macro


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inter-annotator agreement (Cohen's κ)")
    ap.add_argument("files", nargs="+", help="1–3 CSV files, or 1 file with --cols")
    ap.add_argument("--field", default="gold_tag",
                    help="Column name for labels when using separate files (default: gold_tag)")
    ap.add_argument("--cols", nargs="+", default=None,
                    help="2 or 3 annotator column names when using a single file")
    a = ap.parse_args(argv)

    if len(a.files) == 1:
        # Single file with multiple annotator columns
        rows = _read(a.files[0])
        cols = a.cols or ["annotator_1", "annotator_2"]
        if len(cols) < 2 or len(cols) > 3:
            ap.error("--cols must list 2 or 3 column names")
        label_map = {c: [r[c] for r in rows] for c in cols}
        n = len(rows)

    elif len(a.files) in (2, 3):
        # 2 or 3 separate annotation sheet files, joined on qid
        readers = [_read(fp) for fp in a.files]
        # Build qid → label dicts per file
        per_file = [{r["qid"]: r[a.field] for r in rdr} for rdr in readers]
        # Common qids only
        common = sorted(set(per_file[0]) & set(per_file[1]) &
                        (set(per_file[2]) if len(per_file) == 3 else set(per_file[0])))
        if not common:
            ap.error("No common qids found across files. Check the --field column exists in all files.")
        annotator_names = [chr(ord("A") + i) for i in range(len(a.files))]
        label_map = {name: [pf[q] for q in common] for name, pf in zip(annotator_names, per_file)}
        n = len(common)

    else:
        ap.error("Provide 1, 2, or 3 CSV files.")

    macro = _print_pairwise(label_map, n)
    return macro


if __name__ == "__main__":
    main()
