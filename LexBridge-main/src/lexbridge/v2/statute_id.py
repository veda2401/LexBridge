"""Task 2 — statute identification (facts → offence) and Task 3 — cross-code embeddings.

Input: a judgment with EVERY section number and code name masked, so only facts and reasoning remain.
Gold: the offences the judge explicitly cited, canonicalised across the transition (BNS 103 → IPC 302), so an
IPC-era and a BNS-era murder case carry the same label.

Systems
  bm25      — BM25 of the masked text against statute text (no training)
  dense     — MiniLM (general English) passages vs statute text, max over passages (no training)
  tfidf_lr  — TF-IDF + one-vs-rest logistic regression (supervised, train split)
  dense_ft  — MiniLM fine-tuned contrastively on train-split (case passage, section text) pairs and on
              (IPC text, BNS text) pairs from the mapping table: one embedding space for both codes
  ensemble  — reciprocal-rank fusion of tfidf_lr and dense_ft (the v2 pipeline's choice)
  phi3_zero — phi3:mini asked for the sections directly (open generation)
  phi3_cand — phi3:mini choosing from the ensemble's top-10 candidates (constrained)
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from ..index.sparse import tokenize
from ..schemas import normalize_section
from .common import KB, OUT, doc_labels, explicit_refs, mask_sections, strip_codes

BASE = "sentence-transformers/all-MiniLM-L6-v2"
FT_DIR = OUT / "minilm_crosscode"


def label_text(kb: KB, lab: str) -> str:
    ipc = kb.by_id.get(lab)
    parts = [kb.title(lab)]
    if ipc:
        parts.append(ipc.text[:700])
    for n in kb.counterparts(lab):
        s = kb.by_id.get(n)
        if s:
            parts.append(s.text[:500])
    return " ".join(p for p in parts if p)


def passages(text: str, words: int = 180, max_n: int = 10) -> list[str]:
    w = text.split()
    ps = [" ".join(w[i:i + words]) for i in range(0, len(w), words)]
    return [p for p in ps if len(p) > 80][:max_n] or [text[:1200]]


def build_docs(judgments, kb: KB, labels: list[str] | None = None, max_words: int = 2500):
    rows = []
    for j in judgments:
        labs = doc_labels(j, kb)
        if labels is not None:
            labs &= set(labels)
        if not labs:
            continue
        masked = mask_sections(j.text[:60000])
        rows.append({"doc_id": j.doc_id, "date": j.date, "labels": sorted(labs),
                     "text": " ".join(masked.split()[:max_words]), "raw": j.text[:60000]})
    return rows


def label_space(train_docs, min_docs: int = 15) -> list[str]:
    c = Counter(l for d in train_docs for l in d["labels"])
    return sorted(l for l, n in c.items() if n >= min_docs)


def cited_windows(raw: str, kb: KB, labels: set[str], width: int = 450) -> list[tuple[str, str]]:
    """(masked passage around an explicit citation, canonical label): positive pairs for fine-tuning."""
    out = []
    for r in explicit_refs(raw):
        if r.code not in ("IPC", "BNS"):
            continue
        for c in kb.canonical(f"{r.code}_{normalize_section(r.section)}"):
            if c in labels:
                win = raw[max(0, r.start - width): r.end + width]
                out.append((mask_sections(win), c))
    return out


# --------------------------------------------------------------------------- rankers
class BM25Ranker:
    def __init__(self, kb, labels):
        self.labels = labels
        self.bm = BM25Okapi([tokenize(label_text(kb, l)) or ["_"] for l in labels])

    def rank(self, text: str) -> list[str]:
        s = self.bm.get_scores(tokenize(" ".join(text.split()[:700])))
        return [self.labels[i] for i in np.argsort(-s)]


class DenseRanker:
    def __init__(self, kb, labels, model_path: str = BASE):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(str(model_path), device="cpu")
        self.labels = labels
        self.L = self.m.encode([label_text(kb, l) for l in labels], normalize_embeddings=True, batch_size=32)

    def scores(self, text: str) -> np.ndarray:
        P = self.m.encode(passages(text), normalize_embeddings=True, batch_size=16)
        return (P @ self.L.T).max(0)

    def rank(self, text: str) -> list[str]:
        return [self.labels[i] for i in np.argsort(-self.scores(text))]

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        """Document vector = mean of passage vectors (for precedent retrieval)."""
        out = []
        for t in texts:
            P = self.m.encode(passages(t, max_n=6), normalize_embeddings=True, batch_size=16)
            v = P.mean(0)
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.array(out)


class TfidfLR:
    def __init__(self, labels):
        self.labels = labels

    def fit(self, docs):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.6, max_features=80000,
                                   sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
        X = self.vec.fit_transform([d["text"] for d in docs])
        self.mlb = MultiLabelBinarizer(classes=self.labels)
        Y = self.mlb.fit_transform([[l for l in d["labels"] if l in self.labels] for d in docs])
        self.clf = OneVsRestClassifier(LogisticRegression(C=8.0, max_iter=2000, class_weight="balanced"), n_jobs=4)
        self.clf.fit(X, Y)
        return self

    def scores(self, text: str) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform([text]))[0]

    def rank(self, text: str) -> list[str]:
        return [self.labels[i] for i in np.argsort(-self.scores(text))]


def rrf(*rankings, k: int = 20) -> list[str]:
    s = Counter()
    for r in rankings:
        for i, l in enumerate(r):
            s[l] += 1.0 / (k + i + 1)
    return [l for l, _ in s.most_common()]


# --------------------------------------------------------------------------- contrastive fine-tuning
def finetune(kb: KB, train_docs, labels, train_map_ids: set[str], epochs: int = 1, max_pairs: int = 4000,
             batch: int = 24, lr: float = 3e-5):
    """In-batch-negatives contrastive loss (MultipleNegativesRanking) on (case passage, section text) and
    (IPC text, BNS text) pairs, train split only. Plain CPU loop: each batch has distinct positives."""
    import random

    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(7)
    torch.set_num_threads(6)
    rng = random.Random(7)

    class InputExample:  # minimal stand-in
        def __init__(self, texts):
            self.texts = texts
    lt = {l: label_text(kb, l) for l in labels}
    pairs = []
    for d in train_docs:
        ws = cited_windows(d["raw"], kb, set(labels))
        rng.shuffle(ws)
        seen = set()
        for w, c in ws:
            if c not in seen:
                seen.add(c)
                pairs.append(InputExample(texts=[w, lt[c]]))
    rng.shuffle(pairs)
    pairs = pairs[:max_pairs]
    n_case = len(pairs)
    for m in kb.mappings:
        if m.old_id in train_map_ids and m.new_id:
            a, b = kb.by_id.get(m.old_id), kb.by_id.get(m.new_id)
            if a and b and a.text and b.text:
                pairs.append(InputExample(texts=[f"{a.title}. {a.text[:600]}", f"{b.title}. {b.text[:600]}"]))
    model = SentenceTransformer(BASE, device="cpu")
    model.max_seq_length = 160
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    import time as _t
    t0, step, losses_ = _t.time(), 0, []
    for ep in range(epochs):
        rng.shuffle(pairs)
        pool = list(pairs)
        while pool:  # greedy batches with distinct positives (no false in-batch negatives)
            b, seen, rest = [], set(), []
            for p in pool:
                if len(b) < batch and p.texts[1] not in seen:
                    b.append(p)
                    seen.add(p.texts[1])
                else:
                    rest.append(p)
            pool = rest
            if len(b) < 4:
                break
            model.train()
            fa = model.tokenize([p.texts[0] for p in b])
            fb = model.tokenize([p.texts[1] for p in b])
            ea = F.normalize(model(fa)["sentence_embedding"], dim=-1)
            eb = F.normalize(model(fb)["sentence_embedding"], dim=-1)
            loss = F.cross_entropy(ea @ eb.T * 20.0, torch.arange(len(b)))
            loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            losses_.append(float(loss))
            if step % 20 == 0:
                print(f"  ft step {step} loss {sum(losses_[-20:]) / 20:.3f} ({_t.time() - t0:.0f}s)", flush=True)
    model.eval()
    FT_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(FT_DIR))
    return {"case_pairs": n_case, "mapping_pairs": len(pairs) - n_case, "epochs": epochs, "steps": step,
            "first_loss": round(sum(losses_[:10]) / 10, 3), "last_loss": round(sum(losses_[-10:]) / 10, 3),
            "seconds": round(_t.time() - t0)}


# --------------------------------------------------------------------------- phi3 baselines
SYS = ("You are an expert in Indian criminal law. Identify the Indian Penal Code (IPC) offence sections that the "
       "facts describe.")


def _excerpt(text: str, n: int = 300) -> str:
    """Skip the cause-title header: start at the first facts cue (FIR, prosecution case, deceased, ...)."""
    m = re.search(r"(?i)\b(F\.?I\.?R|prosecution|complainant|deceased|victim|allegation)", text)
    start = max(0, m.start() - 200) if m else 0
    return " ".join(text[start:].split()[:n])


def phi3_zero(llm, text: str) -> list[str]:
    p = (f"FACTS (section numbers removed):\n{_excerpt(text)}\n\nList the IPC sections (numbers only) for the "
         f'offences involved, most important first, at most 5. Reply as JSON: {{"sections": ["302", "..."]}}')
    secs = llm.json(p, SYS, max_tokens=60).get("sections", [])
    out = []
    for s in secs if isinstance(secs, list) else []:
        m = re.search(r"\d{1,3}[A-Za-z]?", str(s))
        if m:
            out.append(f"IPC_{normalize_section(m.group(0))}")
    return list(dict.fromkeys(out))


def phi3_cand(llm, kb: KB, text: str, cands: list[str]) -> list[str]:
    opts = "\n".join(f"{c.split('_')[1]}: {kb.title(c)}" for c in cands)
    p = (f"FACTS (section numbers removed):\n{_excerpt(text)}\n\nCANDIDATE IPC SECTIONS:\n{opts}\n\nPick the "
         f"candidates that match the offences in the facts, most important first (at most 3). Only use numbers "
         f'from the candidate list. Reply as JSON: {{"sections": ["..."]}}')
    secs = llm.json(p, SYS, max_tokens=40).get("sections", [])
    allowed = {c.split("_")[1]: c for c in cands}
    picked = [allowed[normalize_section(re.sub(r"[^0-9A-Za-z]", "", str(s)))] for s in (secs if isinstance(secs, list) else [])
              if normalize_section(re.sub(r"[^0-9A-Za-z]", "", str(s))) in allowed]
    picked = list(dict.fromkeys(picked))
    return picked + [c for c in cands if c not in picked]  # constrained: fall back to the ranker's order


# --------------------------------------------------------------------------- metrics
def rank_metrics(golds: list[list[str]], ranks: list[list[str]], kb: KB | None = None) -> dict:
    p1, r5, mrr, hall = [], [], [], []
    for g, r in zip(golds, ranks):
        g = set(g)
        p1.append(1.0 if r and r[0] in g else 0.0)
        r5.append(len(g & set(r[:5])) / len(g))
        rr = next((1 / (i + 1) for i, l in enumerate(r[:20]) if l in g), 0.0)
        mrr.append(rr)
        if kb is not None:
            top = r[:5]
            hall.append(sum(not kb.exists("IPC", l.split("_")[1]) for l in top) / max(len(top), 1))
    out = {"n": len(golds), "P@1": round(float(np.mean(p1)), 4), "R@5": round(float(np.mean(r5)), 4),
           "MRR": round(float(np.mean(mrr)), 4)}
    if kb is not None:
        out["nonexistent_section_rate"] = round(float(np.mean(hall)), 4)
    return out
