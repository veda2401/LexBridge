"""Export blank annotation sheets for three human annotators.

python benchmark/export_annotation_sheets.py   (uses active config: sample or real)
  → <benchmark>/annotation_sheet_A.csv   ← Annotator A fills in
  → <benchmark>/annotation_sheet_B.csv   ← Annotator B fills in
  → <benchmark>/annotation_sheet_C.csv   ← Annotator C fills in
  → <benchmark>/mapping_review.csv       (real profile: suspect rows first)

Each sheet has BLANK gold columns (gold_section, gold_governing, gold_tag, gold_docs).
The suggested_* columns carry silver hints and pooled top-10 doc IDs for reference only.
Annotators must NOT copy suggested values — they must judge independently against the bare acts.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lexbridge.config import get_config  # noqa: E402

# Columns for each annotator sheet
COLS = [
    "qid",
    "category",
    "question",
    "offence_date",
    # --- hints (read-only for annotator) ---
    "suggested_gold_section",
    "suggested_governing",
    "suggested_docs_top10",   # pooled top-10 doc IDs from silver retrieval
    # --- annotator fills these in ---
    "gold_section",
    "gold_governing",
    "gold_tag",
    "gold_docs",
    "question_valid",
    "notes",
]

# Allowed values to remind annotators (placed in header comment, not enforced here)
VALID_TAGS = ("DIRECTLY_APPLICABLE", "APPLICABLE_WITH_CAVEAT", "REVIEW_REQUIRED", "NOT_APPLICABLE")
VALID_GOVERNING = ("current", "old", "")


def _top10_docs(q: dict) -> str:
    """Return semicolon-joined top-10 pooled doc IDs from the question record.

    Priority:
      1. gold_docs[:10]  — silver-verified relevant docs
      2. distractor_docs — added to pool so annotators also evaluate boundary cases
    Pooling is gold_docs + distractor_docs, deduplicated, capped at 10.
    """
    gold = q.get("gold_docs") or []
    distractors = q.get("distractor_docs") or []
    # pool: gold first (most likely relevant), then distractors for boundary evaluation
    seen: set[str] = set()
    pool: list[str] = []
    for doc_id in gold + distractors:
        if doc_id not in seen:
            seen.add(doc_id)
            pool.append(doc_id)
        if len(pool) == 10:
            break
    return ";".join(pool)


def export_sheets_for_dir(bdir: Path) -> None:
    qa_path = bdir / "lexbridge_qa_sample.jsonl"
    if not qa_path.exists():
        return

    qs = [json.loads(l) for l in qa_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    for who in ("A", "B", "C"):
        out_path = bdir / f"annotation_sheet_{who}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            for q in qs:
                w.writerow({
                    "qid": q["qid"],
                    "category": q["category"],
                    "question": q["question"],
                    "offence_date": q.get("offence_date") or "",
                    # Hints — silver labels for reference only
                    "suggested_gold_section": q.get("gold_section") or "",
                    "suggested_governing": q.get("gold_governing") or "",
                    "suggested_docs_top10": _top10_docs(q),
                    # Gold columns — LEFT BLANK for the human annotator to fill
                    "gold_section": "",
                    "gold_governing": "",
                    "gold_tag": "",
                    "gold_docs": "",
                    "question_valid": "",
                    "notes": "",
                })
        print(f"  → {out_path}  ({len(qs)} rows, gold columns blank)")

    # Clean up any legacy machine-labeled duplicate files
    for legacy in bdir.glob("annotation_sheet_*_silver.csv"):
        legacy.unlink(missing_ok=True)


def main():
    cfg = get_config()
    bdirs = [cfg.path("benchmark")]
    real_bdir = ROOT / "data" / "benchmark_real"
    if real_bdir.exists() and real_bdir not in bdirs:
        bdirs.append(real_bdir)

    for bdir in bdirs:
        print(f"Exporting blank annotation sheets to {bdir}:")
        export_sheets_for_dir(bdir)

    print(f"\nBlank annotation sheets exported → annotation_sheet_{{A,B,C}}.csv")
    print(f"Valid gold_tag values: {', '.join(VALID_TAGS)}")
    print(f"Valid gold_governing values: current | old | (blank if not applicable)")
    print("Annotators: fill in gold_section, gold_governing, gold_tag, gold_docs, question_valid, notes.")

    # mapping_review.csv (separate reviewer artefact with blank review fields)
    ver = cfg.path("processed") / "mapping_verification.csv"
    if ver.exists():
        rows = list(csv.DictReader(open(ver, encoding="utf-8")))
        order = {"suspect": 0, "unchecked": 1, "consistent": 2}
        rows.sort(key=lambda r: (order.get(r.get("status", ""), 3), r.get("old", "")))
        cols = list(rows[0]) + ["reviewer_new_section", "reviewer_change_type", "reviewer_verified", "reviewer_notes"]
        for r in rows:
            r["reviewer_new_section"] = ""
            r["reviewer_change_type"] = ""
            r["reviewer_verified"] = ""
            r["reviewer_notes"] = ""
        for bdir in bdirs:
            with open(bdir / "mapping_review.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
            print(f"{len(rows)} mappings → {bdir}/mapping_review.csv (blank review fields, suspect first)")


if __name__ == "__main__":
    main()
