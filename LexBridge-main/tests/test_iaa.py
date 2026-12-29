"""Unit tests for benchmark/compute_iaa.py and agreement calculation."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmark.compute_iaa import compute_report, compute_single_file_report
from lexbridge.eval.agreement import cohen_kappa, pairwise_kappa


def test_cohen_kappa_perfect_agreement():
    r1 = ["A", "B", "A", "C"]
    r2 = ["A", "B", "A", "C"]
    kappa = cohen_kappa(r1, r2)
    assert kappa == 1.0


def test_cohen_kappa_partial_agreement():
    r1 = ["A", "A", "B", "B"]
    r2 = ["A", "B", "B", "B"]
    kappa = cohen_kappa(r1, r2)
    assert 0.0 < kappa < 1.0


def test_compute_single_file_report(tmp_path):
    f = tmp_path / "ratings.csv"
    with open(f, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["qid", "ann1", "ann2"])
        w.writerow(["q1", "cat1", "cat1"])
        w.writerow(["q2", "cat2", "cat2"])
        w.writerow(["q3", "cat1", "cat2"])
        w.writerow(["q4", "cat2", "cat2"])

    res = compute_single_file_report(str(f), ["ann1", "ann2"])
    assert res["n"] == 4
    assert "ann1-ann2" in res["pairs"]
    assert res["pairs"]["ann1-ann2"]["percent_agree"] == 0.75


def test_compute_report_blank_sheets(tmp_path):
    # Two blank sheets
    f_a = tmp_path / "sheet_a.csv"
    f_b = tmp_path / "sheet_b.csv"
    for fp_path in (f_a, f_b):
        with open(fp_path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["qid", "gold_section", "gold_governing", "gold_tag"])
            w.writerow(["q1", "", "", ""])
            w.writerow(["q2", "", "", ""])

    report = compute_report([str(f_a), str(f_b)])
    # For blank sheets, each field has 0 filled rows
    for field in ["gold_section", "gold_governing", "gold_tag"]:
        assert report["fields"][field]["n"] == 0
