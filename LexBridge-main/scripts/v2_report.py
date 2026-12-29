"""Collect results/v2/*.json into results/v2/RESULTS_TABLES.md (numbers only; the narrative is in REPORT_v2.md)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "v2"


def load(n):
    p = OUT / n
    return json.loads(p.read_text()) if p.exists() else None


def table(rows, cols):
    head = "| system | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
    return head + "".join(f"| {k} | " + " | ".join("" if v.get(c) is None else str(v.get(c)) for c in cols) + " |\n"
                          for k, v in rows.items())


md = ["# LexBridge v2 — result tables (auto-generated)\n"]
a = load("analytics.json")
if a:
    md.append("## Corpus analytics\n")
    for k, v in a.items():
        if not isinstance(v, (dict, list)):
            md.append(f"- **{k}**: {v}")
    md.append("")
r = load("resolver_eval.json")
if r:
    for mode in ("one", "hard"):
        if mode in r:
            md.append(f"## Code resolution — setting `{mode}` (test n={r[mode]['n_test']})\n")
            md.append(table(r[mode]["systems"], ["n", "accuracy", "macro_f1", "acc_collision_numbers", "acc_new_codes", "unresolved_rate", "seconds_per_call"]))
s = load("statute_id_eval.json")
if s:
    md.append(f"## Statute identification (facts → offence; {s['labels']} labels, test docs {s['n_test_docs']})\n")
    md.append(table(s["systems"], ["n", "P@1", "R@5", "MRR", "nonexistent_section_rate", "outside_label_space_rate", "s_per_call"]))
    if "cross_era_train_old_test_new" in s:
        c = s["cross_era_train_old_test_new"]
        md.append("### Cross-era: train on IPC-era only, test on BNS-era\n")
        md.append(table({k: v for k, v in c.items() if isinstance(v, dict)}, ["n", "P@1", "R@5", "MRR"]))
    if "crosscode_section_retrieval_heldout_rows" in s:
        c = s["crosscode_section_retrieval_heldout_rows"]
        md.append(f"### BNS section text → IPC counterpart (held-out mapping rows, n={c['n']})\n")
        md.append(table({k: v for k, v in c.items() if isinstance(v, dict)}, ["Acc@1", "MRR"]))
t = load("retrieval_eval.json")
if t:
    md.append(f"## Cross-code precedent retrieval (BNS-era queries {t['n_queries']} → IPC-era corpus {t['n_corpus']})\n")
    md.append(table(t["systems"], ["P@5", "nDCG@5", "collision@5"]))
e = load("e2e_eval.json")
if e:
    md.append("## End to end: message → sections + act + old⇄new mapping\n")
    md.append(table(e["systems"], ["messages", "gold_refs", "detection_recall", "act_accuracy", "mapping_accuracy", "hallucinated_or_invalid_rate", "seconds_per_message"]))
    for era_ in ("old", "new"):
        md.append(f"### {era_}-era judgments\n")
        md.append(table({k: v[f"{era_}_era"] for k, v in e["systems"].items()}, ["messages", "act_accuracy", "mapping_accuracy", "hallucinated_or_invalid_rate"]))
(OUT / "RESULTS_TABLES.md").write_text("\n".join(md))
print("\n".join(md))
