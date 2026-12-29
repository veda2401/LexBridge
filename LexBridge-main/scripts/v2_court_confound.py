"""Is the era signal really "which High Court"? Per-court checks on the same leak-free split.

Court = the eCourts CNR prefix in the doc id (BRHC = Patna, MPHC = Madhya Pradesh, ...); the `court`
field in the parquet is empty. Patna has both eras in bulk (522 old / 933 new), so it is the controlled
setting: same court, different era.

  A. code resolver (hard): court-only baselines, per court × era accuracy, leave-Patna-out training
  B. statute identification (TF-IDF LR): per court, leave-Patna-out, and era transfer with court fixed
  C. probes: how well masked text predicts court, and era inside one court; NMF topics inside Patna

PYTHONPATH=src python scripts/v2_court_confound.py   → results/v2/court_confound.json
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from lexbridge.v2 import resolver_ml as R
from lexbridge.v2 import statute_id as S
from lexbridge.v2.analytics import topic_shift
from lexbridge.v2.common import KB, dump, era, load_judgments, mask_sections, split_of

PATNA = "BRHC"


def court(doc_id: str) -> str:
    c = doc_id.split("-", 1)[-1][:4]
    return c if c.isalpha() else "other"


def log(*a):
    print(*a, flush=True)


kb = KB()
js = load_judgments()
sp = {s: [j for j in js if split_of(j.doc_id) == s] for s in ("train", "dev", "test")}
out: dict = {"court_counts": {}}
cc = Counter((court(j.doc_id), era(j.date)) for j in js)
for c in sorted({k[0] for k in cc}, key=lambda c: -(cc[(c, "old")] + cc[(c, "new")])):
    out["court_counts"][c] = {"old": cc[(c, "old")], "new": cc[(c, "new")]}

# ------------------------------------------------------------------ A. code resolver
tr, dv, te = (R.build_examples(sp[s], "hard") for s in ("train", "dev", "test"))
gold = [x["gold"] for x in te]


def majority(train, key):
    c = defaultdict(Counter)
    for x in train:
        c[key(x)][x["gold"]] += 1
    best = {k: v.most_common(1)[0][0] for k, v in c.items()}
    dflt = Counter(x["gold"] for x in train).most_common(1)[0][0]
    return lambda x: best.get(key(x), dflt)


date_b = majority(tr, lambda x: era(x["date"]))
court_b = majority(tr, lambda x: court(x["doc_id"]))
court_era_b = majority(tr, lambda x: (court(x["doc_id"]), era(x["date"])))
# number + court (no context): how much does knowing the court add on top of the number prior?
num_era_b = majority(tr, lambda x: (x["section"], era(x["date"])))
num_court_era_b = majority(tr, lambda x: (x["section"], court(x["doc_id"]), era(x["date"])))
ml = R.MLResolver(kb).fit(tr, dv)
pred_ml = ml.predict_many(te)
A = {"baselines": {
    "date_only": R.score(gold, [date_b(x) for x in te], te, kb),
    "court_only": R.score(gold, [court_b(x) for x in te], te, kb),
    "court+era": R.score(gold, [court_era_b(x) for x in te], te, kb),
    "number+era (lookup)": R.score(gold, [num_era_b(x) for x in te], te, kb),
    "number+court+era (lookup)": R.score(gold, [num_court_era_b(x) for x in te], te, kb),
    "ml_resolver_v2": R.score(gold, pred_ml, te, kb)}}
log("A baselines", {k: v["accuracy"] for k, v in A["baselines"].items()})

cells = defaultdict(list)
for i, x in enumerate(te):
    cells[(court(x["doc_id"]), era(x["date"]))].append(i)
A["per_court_era"] = {}
for (c, e), idx in sorted(cells.items(), key=lambda kv: -len(kv[1])):
    if len(idx) < 30:
        continue
    g = [gold[i] for i in idx]
    A["per_court_era"][f"{c}/{e}"] = {
        "n": len(idx),
        "ml_resolver_v2": round(accuracy_score(g, [pred_ml[i] for i in idx]), 4),
        "date_only": round(accuracy_score(g, [date_b(te[i]) for i in idx]), 4),
        "court+era": round(accuracy_score(g, [court_era_b(te[i]) for i in idx]), 4)}
log("A per court/era", A["per_court_era"])

# leave-Patna-out: the model never sees a Patna judgment, tested on Patna
tr_np = [x for x in tr if court(x["doc_id"]) != PATNA]
dv_np = [x for x in dv if court(x["doc_id"]) != PATNA]
te_p = [i for i, x in enumerate(te) if court(x["doc_id"]) == PATNA]
ml_np = R.MLResolver(kb).fit(tr_np, dv_np)
sub = [te[i] for i in te_p]
pred_np = ml_np.predict_many(sub)
A["leave_patna_out"] = {"n_train": len(tr_np), "n_train_full": len(tr), "n_test_patna": len(sub),
                        "trained_with_patna": R.score([gold[i] for i in te_p], [pred_ml[i] for i in te_p], sub, kb),
                        "trained_without_patna": R.score([x["gold"] for x in sub], pred_np, sub, kb)}
for e in ("old", "new"):
    idx = [k for k, x in enumerate(sub) if era(x["date"]) == e]
    A["leave_patna_out"][f"patna_{e}"] = {
        "n": len(idx),
        "with": round(accuracy_score([sub[k]["gold"] for k in idx], [pred_ml[te_p[k]] for k in idx]), 4),
        "without": round(accuracy_score([sub[k]["gold"] for k in idx], [pred_np[k] for k in idx]), 4)}
log("A leave-Patna-out", A["leave_patna_out"]["trained_with_patna"]["accuracy"],
    A["leave_patna_out"]["trained_without_patna"]["accuracy"])
out["code_resolver_hard"] = A

# ------------------------------------------------------------------ B. statute identification
tr_d0 = S.build_docs(sp["train"], kb)
labels = S.label_space(tr_d0)
tr_d = S.build_docs(sp["train"], kb, labels)
te_d = S.build_docs(sp["test"], kb, labels)
lr = S.TfidfLR(labels).fit(tr_d)
rk = [lr.rank(d["text"]) for d in te_d]
g = [d["labels"] for d in te_d]
B = {"labels": len(labels), "all": S.rank_metrics(g, rk), "per_court_era": {}}
cells = defaultdict(list)
for i, d in enumerate(te_d):
    cells[(court(d["doc_id"]), era(d["date"]))].append(i)
for (c, e), idx in sorted(cells.items(), key=lambda kv: -len(kv[1])):
    if len(idx) >= 20:
        B["per_court_era"][f"{c}/{e}"] = S.rank_metrics([g[i] for i in idx], [rk[i] for i in idx])
log("B per court/era", {k: v["P@1"] for k, v in B["per_court_era"].items()})

te_pi = [i for i, d in enumerate(te_d) if court(d["doc_id"]) == PATNA]
lr_np = S.TfidfLR(labels).fit([d for d in tr_d if court(d["doc_id"]) != PATNA])
B["leave_patna_out"] = {
    "n_test_patna": len(te_pi),
    "trained_with_patna": S.rank_metrics([g[i] for i in te_pi], [rk[i] for i in te_pi]),
    "trained_without_patna": S.rank_metrics([g[i] for i in te_pi], [lr_np.rank(te_d[i]["text"]) for i in te_pi])}
log("B leave-Patna-out", B["leave_patna_out"]["trained_with_patna"]["P@1"],
    B["leave_patna_out"]["trained_without_patna"]["P@1"])

# era transfer with the court fixed: Patna-only training sets of equal size, tested on Patna test docs
p_old = [d for d in tr_d if court(d["doc_id"]) == PATNA and era(d["date"]) == "old"]
p_new = [d for d in tr_d if court(d["doc_id"]) == PATNA and era(d["date"]) == "new"]
n = min(len(p_old), len(p_new))
rng = random.Random(11)
p_old, p_new = rng.sample(p_old, n), rng.sample(p_new, n)
B["patna_era_transfer"] = {"n_train_each": n}
for tr_name, trs in (("train_old", p_old), ("train_new", p_new)):
    m = S.TfidfLR(labels).fit(trs)
    for e in ("old", "new"):
        idx = [i for i in te_pi if era(te_d[i]["date"]) == e]
        B["patna_era_transfer"][f"{tr_name}→test_{e}"] = {
            **S.rank_metrics([g[i] for i in idx], [m.rank(te_d[i]["text"]) for i in idx])}
log("B Patna era transfer", {k: v["P@1"] for k, v in B["patna_era_transfer"].items() if isinstance(v, dict)})
out["statute_id_tfidf_lr"] = B

# ------------------------------------------------------------------ C. probes
def masked(j):
    return " ".join(mask_sections(j.text[:30000]).split()[:1500])


def probe(train, test, y):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.6, max_features=60000, sublinear_tf=True,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    Xtr = vec.fit_transform([masked(j) for j in train])
    clf = LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced").fit(Xtr, [y(j) for j in train])
    p = clf.predict(vec.transform([masked(j) for j in test]))
    t = [y(j) for j in test]
    return {"n_train": len(train), "n_test": len(test), "accuracy": round(accuracy_score(t, p), 4),
            "balanced_accuracy": round(balanced_accuracy_score(t, p), 4),
            "majority": round(Counter(t).most_common(1)[0][1] / len(t), 4)}


dated = lambda s: [j for j in sp[s] if j.date]
big = {c for c, v in out["court_counts"].items() if v["old"] + v["new"] >= 50}
C = {"court_from_masked_text (courts with ≥50 docs)":
         probe([j for j in dated("train") if court(j.doc_id) in big],
               [j for j in dated("test") if court(j.doc_id) in big], lambda j: court(j.doc_id)),
     "era_from_masked_text (all courts)": probe(dated("train"), dated("test"), lambda j: era(j.date)),
     "era_from_masked_text (Patna only)":
         probe([j for j in dated("train") if court(j.doc_id) == PATNA],
               [j for j in dated("test") if court(j.doc_id) == PATNA], lambda j: era(j.date))}
log("C probes", C)
C["topics_patna_only"] = topic_shift([j for j in js if court(j.doc_id) == PATNA], n_topics=8)
out["probes"] = C
dump(out, "court_confound.json")
log("wrote results/v2/court_confound.json")
