"""Which features carry the learned code resolver? (hard setting, same leak-free split)."""
import json
import sys
from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from lexbridge.v2 import resolver_ml as R
from lexbridge.v2.common import KB, dump, era, load_judgments, split_of

kb = KB()
js = load_judgments()
sp = {s: [j for j in js if split_of(j.doc_id) == s] for s in ("train", "dev", "test")}
tr, te = R.build_examples(sp["train"], "hard"), R.build_examples(sp["test"], "hard")
ml = R.MLResolver(kb)
ml._priors(tr)
Xtr, Xte = ml._X(tr, held_out=False, fit=True), ml._X(te, held_out=True)
ntf = len(ml.tfidf.vocabulary_)
ytr, yte = [x["gold"] for x in tr], [x["gold"] for x in te]
# dense block layout: 6 acts × 8 features, then 5 global features
per = ["exists", "exists_unknown", "heading_sim", "p_act|num", "p_act|num,era", "near_free", "near_attached", "doc_share"]
cols = {name: [ntf + a * 8 + i for a in range(6)] for i, name in enumerate(per)}
glob = list(range(ntf + 48, ntf + 53))
dense = list(range(ntf, ntf + 53))
sets = {
    "full": list(range(Xtr.shape[1])),
    "tfidf_only": list(range(ntf)),
    "structured_only": dense,
    "number_prior_only (p_act|num)": cols["p_act|num"],
    "prior+era (p_act|num,era + era)": cols["p_act|num,era"] + glob[:3],
    "full_minus_priors": [c for c in range(Xtr.shape[1]) if c not in set(cols["p_act|num"] + cols["p_act|num,era"])],
    "full_minus_tfidf": dense,
}
out = {}
for name, c in sets.items():
    m = LogisticRegression(C=8.0, max_iter=3000).fit(Xtr[:, c], ytr)
    out[name] = R.score(yte, list(m.predict(Xte[:, c])), te, kb)
    print(name, out[name]["accuracy"], out[name]["macro_f1"], flush=True)
dump(out, "resolver_ablation.json")
