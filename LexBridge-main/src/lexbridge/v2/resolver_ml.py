"""Task 1 — code resolution as text classification (which act does "Section 302" belong to?).

Training data needs no annotation (masked-code supervision): every explicit citation the judge wrote,
"Section 302 IPC", becomes an example once "IPC" is deleted. Two settings:
  * one  — only this citation's code name is removed (other citations in the document keep theirs)
  * hard — every code name in the document is removed (the realistic "u/s 302" case)

Model: multinomial logistic regression over
  * TF-IDF word 1–2-grams of the ±150-char window (offence words, procedural words, the number itself)
  * structured features per candidate act: section exists in that act, heading similarity with the window,
    P(act | number) and P(act | number, era) counted on TRAIN documents only, nearest free code mention,
    the document's code-mention share; plus the era of the document date and procedure/evidence cues.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from ..nlp.code_resolver import EVIDENCE_CUES, PROCEDURE_CUES, CodeResolver, HeadingLexicon, NumberPrior
from ..nlp.section_ner import extract_sections, find_code_mentions
from ..schemas import SectionRef, normalize_section
from .common import CODES, FAMILY, KB, TRANSITION, era, strip_codes

W = 300


class _Ctx:
    def __init__(self, mentions, attached, dominant):
        self.mentions, self.attached, self.dominant = mentions, attached, dominant


def build_examples(judgments, mode: str = "one", per_doc: int = 6, max_chars: int = 80000) -> list[dict]:
    out = []
    for j in judgments:
        text = j.text[:max_chars]
        refs = extract_sections(text)
        expl = [r for r in refs if r.code in CODES]
        if not expl:
            continue
        rng = random.Random(j.doc_id)
        # diversify: one example per distinct (section, code), then sample
        uniq = list({(r.section, r.code): r for r in expl}.values())
        rng.shuffle(uniq)
        doc_mentions = find_code_mentions(text)
        for r in uniq[:per_doc]:
            s, e = r.start, r.end
            left, right = text[max(0, s - W):s], text[e:e + W]
            phrase = strip_codes(text[s:e])
            if mode == "hard":
                left, right = strip_codes(left), strip_codes(right)
                share = Counter()
            else:
                share = Counter(m.code for m in doc_mentions if not (s <= m.start < e))
            out.append({"doc_id": j.doc_id, "date": j.date, "section": normalize_section(r.section),
                        "gold": r.code, "left": left, "phrase": phrase, "right": right, "share": share,
                        "mode": mode})
    return out


def window(ex) -> tuple[str, int, int]:
    w = ex["left"] + ex["phrase"] + ex["right"]
    return w, len(ex["left"]), len(ex["left"]) + len(ex["phrase"])


def ctx_for(ex) -> _Ctx:
    w, s, e = window(ex)
    mentions = [m for m in find_code_mentions(w) if not (s <= m.start < e)]
    refs = [r for r in extract_sections(w) if r.code]
    attached = {m.start for m in mentions if any(r.start <= m.start and m.end <= r.end for r in refs)}
    tot = sum(ex["share"].values())
    dom = None
    if tot >= 2:
        c, n = ex["share"].most_common(1)[0]
        dom = c if n / tot >= 0.7 else None
    return _Ctx(mentions, attached, dom)


# --------------------------------------------------------------------------- baselines
class RuleResolver:
    """The current LexBridge v2 rule cascade (C1), with its corpus prior counted on TRAIN docs only."""

    def __init__(self, kb: KB, train_judgments):
        lex = HeadingLexicon.build(kb.statutes, kb.mappings)
        self.r = CodeResolver(lex, TRANSITION, prior=NumberPrior.from_judgments(train_judgments, TRANSITION))

    def predict(self, ex) -> str | None:
        w, s, e = window(ex)
        ref = SectionRef(section=ex["section"], start=s, end=e)
        return self.r.resolve_ref(ref, w, ex["date"], ctx_for(ex)).code


class DateBaseline:
    """Era of the document date → the most frequent act for that era in TRAIN."""

    def fit(self, exs):
        c = defaultdict(Counter)
        for x in exs:
            c[era(x["date"])][x["gold"]] += 1
        self.best = {k: v.most_common(1)[0][0] for k, v in c.items()}
        self.default = Counter(x["gold"] for x in exs).most_common(1)[0][0]
        return self

    def predict(self, ex):
        return self.best.get(era(ex["date"]), self.default)


PHI3_SYS = ("You are an expert in Indian criminal law. On 1 July 2024 the Bharatiya Nyaya Sanhita (BNS), "
            "Bharatiya Nagarik Suraksha Sanhita (BNSS) and Bharatiya Sakshya Adhiniyam (BSA) replaced the "
            "Indian Penal Code (IPC), Code of Criminal Procedure (CrPC) and Indian Evidence Act (IEA).")


def phi3_predict(llm, ex) -> str | None:
    from .common import parse_code
    w, s, e = window(ex)
    w, s, e = w[max(0, s - 200):e + 200], min(s, 200), min(s, 200) + (e - s)
    d = ex["date"].isoformat() if ex["date"] else "unknown"
    p = (f"Excerpt from an Indian court judgment dated {d}. The name of the Act after the section number "
         f"in <<{w[s:e].strip()}>> has been removed.\n\nEXCERPT:\n{w}\n\n"
         f"Which Act does Section {ex['section']} in <<...>> belong to? Choose one of: IPC, CrPC, IEA, BNS, "
         f'BNSS, BSA. Reply as JSON: {{"code": "<one of the six>"}}')
    return parse_code(llm.json(p, PHI3_SYS, max_tokens=20).get("code"))


# --------------------------------------------------------------------------- learned model
class MLResolver:
    def __init__(self, kb: KB):
        self.kb = kb
        self.lex = HeadingLexicon.build(kb.statutes, kb.mappings)

    def _priors(self, train):
        self.p_num = defaultdict(Counter)
        self.p_num_era = defaultdict(Counter)
        for x in train:
            self.p_num[x["section"]][x["gold"]] += 1
            self.p_num_era[(x["section"], era(x["date"]))][x["gold"]] += 1

    def _dense(self, x, held_out: bool) -> list[float]:
        w, s, e = window(x)
        sec = x["section"]
        f = []
        # leave-one-out on training rows so the prior is not a copy of the label
        def prob(cnt: Counter, c):
            cnt = cnt.copy()
            if not held_out:
                cnt[x["gold"]] -= 1
            tot = sum(max(v, 0) for v in cnt.values())
            return (max(cnt[c], 0) + 0.5) / (tot + 3.0)
        pn, pe = self.p_num.get(sec, Counter()), self.p_num_era.get((sec, era(x["date"])), Counter())
        ctx = ctx_for(x)
        near = {}
        for m in ctx.mentions:
            d = min(abs(m.start - e), abs(s - m.end))
            free = m.start not in ctx.attached
            key = (m.code, free)
            near[key] = max(near.get(key, 0), 1 / (1 + d / 60))
        tot = sum(x["share"].values()) or 1
        for c in CODES:
            known = c in self.kb.sections and len(self.kb.sections[c]) > 100
            ex_ = self.kb.exists(c, sec) if known else None
            f += [1.0 if ex_ else 0.0, 1.0 if ex_ is None else 0.0,
                  self.lex.score(f"{c}_{sec}", w), prob(pn, c), prob(pe, c),
                  near.get((c, True), 0.0), near.get((c, False), 0.0), x["share"].get(c, 0) / tot]
        er = era(x["date"])
        f += [er == "old", er == "new", er == "unknown",
              bool(PROCEDURE_CUES.search(w)), bool(EVIDENCE_CUES.search(w))]
        return [float(v) for v in f]

    def _narrow(self, x) -> str:
        w, s, e = window(x)
        return f"{w[max(0, s - 150):s]} SECNUM{x['section']} {w[e:e + 150]}"

    def _X(self, exs, held_out: bool, fit: bool = False):
        texts = [self._narrow(x) for x in exs]
        if fit:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True,
                                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b|SECNUM\w+")
            T = self.tfidf.fit_transform(texts)
        else:
            T = self.tfidf.transform(texts)
        D = sparse.csr_matrix(np.array([self._dense(x, held_out) for x in exs]) * 3.0)
        return sparse.hstack([T, D]).tocsr()

    def fit(self, train, dev=None):
        self._priors(train)
        X = self._X(train, held_out=False, fit=True)
        y = [x["gold"] for x in train]
        best = None
        for C in ([0.5, 2.0, 8.0] if dev else [2.0]):
            m = LogisticRegression(C=C, max_iter=3000)
            m.fit(X, y)
            if dev:
                acc = accuracy_score([x["gold"] for x in dev], m.predict(self._X(dev, held_out=True)))
                if best is None or acc > best[0]:
                    best = (acc, C, m)
            else:
                best = (None, C, m)
        self.dev_acc, self.C, self.model = best
        return self

    def predict_many(self, exs) -> list[str]:
        return list(self.model.predict(self._X(exs, held_out=True)))

    def predict_proba(self, exs):
        P = self.model.predict_proba(self._X(exs, held_out=True))
        return [dict(zip(self.model.classes_, p)) for p in P]


def score(gold, pred, exs, kb: KB) -> dict:
    gold, pred = list(gold), [p or "NONE" for p in pred]
    coll = [i for i, x in enumerate(exs) if kb.exists("IPC", x["section"]) and kb.exists("BNS", x["section"])]
    new = [i for i, x in enumerate(exs) if FAMILY[x["gold"]] == "new"]
    sub = lambda idx: round(accuracy_score([gold[i] for i in idx], [pred[i] for i in idx]), 4) if idx else None
    return {"n": len(gold), "accuracy": round(accuracy_score(gold, pred), 4),
            "macro_f1": round(f1_score(gold, pred, average="macro", labels=sorted(set(gold))), 4),
            "acc_collision_numbers": sub(coll), "n_collision": len(coll),
            "acc_new_codes": sub(new), "n_new": len(new),
            "unresolved_rate": round(sum(p == "NONE" for p in pred) / len(pred), 4)}
