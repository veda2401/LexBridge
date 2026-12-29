"""Text-analytics study of the judgment corpus: how real is the section-number problem?"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ..nlp.section_ner import extract_sections
from ..schemas import normalize_section
from .common import CODES, KB, era, mask_sections


def corpus_study(judgments, kb: KB) -> dict:
    n_refs = n_expl = 0
    no_code = 0
    collide = 0
    by_month = defaultdict(Counter)
    per_doc_amb = []
    top = {"IPC": Counter(), "BNS": Counter()}
    for j in judgments:
        refs = extract_sections(j.text[:80000])
        amb = 0
        for r in refs:
            n_refs += 1
            sec = normalize_section(r.section)
            if r.code in CODES:
                n_expl += 1
                if r.code in top:
                    top[r.code][sec] += 1
                if j.date:
                    by_month[j.date.strftime("%Y-%m")][r.code] += 1
            else:
                no_code += 1
                amb += 1
                if kb.exists("IPC", sec) and kb.exists("BNS", sec):
                    collide += 1
        per_doc_amb.append(amb / max(len(refs), 1))
    both = sorted(set(kb.sections.get("IPC", ())) & set(kb.sections.get("BNS", ())))
    diff_meaning = [s for s in both if f"IPC_{s}" in kb.fwd and kb.fwd[f"IPC_{s}"].new_id != f"BNS_{s}"]
    months = sorted(m for m in by_month if "2023-01" <= m <= "2026-12")
    return {
        "judgments": len(judgments),
        "by_era": dict(Counter(era(j.date) for j in judgments)),
        "section_mentions": n_refs,
        "mentions_with_explicit_act": n_expl,
        "mentions_without_act_pct": round(100 * no_code / max(n_refs, 1), 2),
        "unlabelled_mentions_whose_number_exists_in_both_IPC_and_BNS_pct": round(100 * collide / max(no_code, 1), 2),
        "section_numbers_in_both_IPC_and_BNS": len(both),
        "of_which_mean_a_different_offence": len(diff_meaning),
        "docs_with_any_unlabelled_mention_pct": round(100 * float(np.mean([a > 0 for a in per_doc_amb])), 2),
        "top_IPC_sections": top["IPC"].most_common(10),
        "top_BNS_sections": top["BNS"].most_common(10),
        "citation_shift_by_month": {m: {c: by_month[m][c] for c in ("IPC", "BNS", "CrPC", "BNSS")} for m in months},
    }


def topic_shift(judgments, n_topics: int = 8) -> dict:
    """NMF topics over masked judgment text; topic share before vs after the transition."""
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [(" ".join(mask_sections(j.text[:30000]).split()[:1500]), era(j.date)) for j in judgments if j.date]
    vec = TfidfVectorizer(max_df=0.5, min_df=10, stop_words="english", max_features=20000,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{3,}\b")
    X = vec.fit_transform([d for d, _ in docs])
    nmf = NMF(n_components=n_topics, random_state=0, init="nndsvda", max_iter=400)
    W = nmf.fit_transform(X)
    terms = np.array(vec.get_feature_names_out())
    eras = np.array([e for _, e in docs])
    out = []
    for k in range(n_topics):
        share = {e: round(float((W[eras == e].argmax(1) == k).mean()) if (eras == e).any() else 0.0, 4)
                 for e in ("old", "new")}
        out.append({"topic": k, "top_terms": terms[np.argsort(-nmf.components_[k])[:10]].tolist(), "share": share})
    return {"n_docs": len(docs), "topics": out}
