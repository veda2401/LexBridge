"""LexBridge v2: build, evaluate against baselines (leak-free), write results/v2/.

PYTHONPATH=src python scripts/v2_run.py [stage ...]
stages: analytics resolver statute retrieval e2e demo   (default: all, in that order)
phi3:mini runs through Ollama (http://localhost:11434); answers are cached in results/v2/phi3_cache.jsonl.
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter

import numpy as np

from lexbridge.nlp.section_ner import extract_sections
from lexbridge.schemas import normalize_section
from lexbridge.v2 import resolver_ml as R
from lexbridge.v2 import statute_id as S
from lexbridge.v2.analytics import corpus_study, topic_shift
from lexbridge.v2.common import CODES, KB, OUT, Phi3, dump, era, load_judgments, parse_code, split_of, strip_codes
from lexbridge.v2.pipeline import LexBridgeV2, load, save

N_PHI3_RES = int(__import__("os").environ.get("N_PHI3_RES", 200))
N_PHI3_SID = int(__import__("os").environ.get("N_PHI3_SID", 100))
N_E2E = int(__import__("os").environ.get("N_E2E", 150))


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def setup():
    kb = KB()
    js = load_judgments()
    sp = {s: [j for j in js if split_of(j.doc_id) == s] for s in ("train", "dev", "test")}
    ids = {s: {j.doc_id for j in v} for s, v in sp.items()}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["dev"]) and not (ids["dev"] & ids["test"])
    log("docs", {s: len(v) for s, v in sp.items()}, "eras", {s: dict(Counter(era(j.date) for j in v)) for s, v in sp.items()})
    return kb, sp


# --------------------------------------------------------------------------- 1. text analytics
def stage_analytics(kb, sp):
    allj = sp["train"] + sp["dev"] + sp["test"]
    out = corpus_study(allj, kb)
    out["topics"] = topic_shift(allj)
    dump(out, "analytics.json")
    log("analytics", {k: v for k, v in out.items() if not isinstance(v, (dict, list))})


# --------------------------------------------------------------------------- 2. code resolution
def stage_resolver(kb, sp):
    llm = Phi3()
    res = {"leakage_controls": [
        "document-level split (70/10/20 by md5 of doc id); duplicate texts removed before splitting",
        "P(act | number) priors and TF-IDF vocabulary fitted on train documents only (leave-one-out on train rows)",
        "gold = act the judge wrote; the system sees the text with that act name deleted (hard: all act names deleted)"]}
    models = {}
    for mode in ("one", "hard"):
        tr, dv, te = (R.build_examples(sp[s], mode) for s in ("train", "dev", "test"))
        log(mode, "examples", len(tr), len(dv), len(te), Counter(x["gold"] for x in te))
        rules = R.RuleResolver(kb, sp["train"])
        date_b = R.DateBaseline().fit(tr)
        ml = R.MLResolver(kb).fit(tr, dv)
        models[mode] = ml
        gold = [x["gold"] for x in te]
        rows = {
            "date_only": R.score(gold, [date_b.predict(x) for x in te], te, kb),
            "rules_lexbridge_v1": R.score(gold, [rules.predict(x) for x in te], te, kb),
            "ml_resolver_v2": R.score(gold, ml.predict_many(te), te, kb),
        }
        rng = random.Random(3)
        sub_idx = sorted(rng.sample(range(len(te)), min(N_PHI3_RES, len(te))))
        sub = [te[i] for i in sub_idx]
        t0 = time.time()
        ph = [R.phi3_predict(llm, x) for x in sub]
        rows["phi3_zero_shot (subset)"] = {**R.score([x["gold"] for x in sub], ph, sub, kb),
                                           "seconds_per_call": round((time.time() - t0) / max(len(sub), 1), 2)}
        sub_ml = [p for i, p in enumerate(ml.predict_many(te)) if i in set(sub_idx)]
        rows["ml_resolver_v2 (same subset)"] = R.score([x["gold"] for x in sub], sub_ml, sub, kb)
        sub_rules = [rules.predict(x) for x in sub]
        rows["rules_lexbridge_v1 (same subset)"] = R.score([x["gold"] for x in sub], sub_rules, sub, kb)
        res[mode] = {"n_train": len(tr), "n_dev": len(dv), "n_test": len(te), "chosen_C": ml.C,
                     "dev_acc": ml.dev_acc, "systems": rows}
        log(mode, json.dumps({k: (v["accuracy"], v["macro_f1"]) for k, v in rows.items()}))
    # model used by the pipeline: trained on both settings
    tr = R.build_examples(sp["train"], "one") + R.build_examples(sp["train"], "hard")
    dv = R.build_examples(sp["dev"], "hard")
    save(R.MLResolver(kb).fit(tr, dv), "resolver.pkl")
    dump(res, "resolver_eval.json")


# --------------------------------------------------------------------------- 3. statute identification
def stage_statute(kb, sp):
    llm = Phi3()
    tr_all = S.build_docs(sp["train"], kb)
    labels = S.label_space(tr_all)
    tr = [d for d in (S.build_docs(sp["train"], kb, labels))]
    te = S.build_docs(sp["test"], kb, labels)
    log("statute id: labels", len(labels), "train", len(tr), "test", len(te))
    train_map_ids = {m.old_id for m in kb.mappings if split_of(m.old_id) != "test"}
    ft_info = S.finetune(kb, tr, labels, train_map_ids)
    log("fine-tuned", ft_info)
    lr = S.TfidfLR(labels).fit(tr)
    bm = S.BM25Ranker(kb, labels)
    dn = S.DenseRanker(kb, labels)
    ft = S.DenseRanker(kb, labels, S.FT_DIR)
    golds = [d["labels"] for d in te]
    ranks = {"bm25": [], "dense_minilm": [], "tfidf_lr": [], "dense_ft_crosscode": [], "ensemble_v2": []}
    for d in te:
        a, b, c, e = bm.rank(d["text"]), dn.rank(d["text"]), lr.rank(d["text"]), ft.rank(d["text"])
        ranks["bm25"].append(a)
        ranks["dense_minilm"].append(b)
        ranks["tfidf_lr"].append(c)
        ranks["dense_ft_crosscode"].append(e)
        ranks["ensemble_v2"].append(S.rrf(c, e))
    out = {"labels": len(labels), "n_train_docs": len(tr), "n_test_docs": len(te), "finetune": ft_info, "systems": {}}
    for k, r in ranks.items():
        out["systems"][k] = S.rank_metrics(golds, r)
        new_idx = [i for i, d in enumerate(te) if era(d["date"]) == "new"]
        out["systems"][k]["new_era_docs"] = S.rank_metrics([golds[i] for i in new_idx], [r[i] for i in new_idx])
    rng = random.Random(5)
    sub = sorted(rng.sample(range(len(te)), min(N_PHI3_SID, len(te))))
    t0 = time.time()
    z = [S.phi3_zero(llm, te[i]["text"]) for i in sub]
    t1 = time.time()
    cnd = [S.phi3_cand(llm, kb, te[i]["text"], ranks["ensemble_v2"][i][:10]) for i in sub]
    t2 = time.time()
    g = [golds[i] for i in sub]
    out["systems"]["phi3_zero_shot (subset)"] = {**S.rank_metrics(g, z, kb), "s_per_call": round((t1 - t0) / len(sub), 2),
                                                 "outside_label_space_rate": round(float(np.mean([
                                                     np.mean([l not in labels for l in p[:5]]) if p else 1.0 for p in z])), 4)}
    out["systems"]["phi3_from_candidates (subset)"] = {**S.rank_metrics(g, cnd, kb), "s_per_call": round((t2 - t1) / len(sub), 2)}
    out["systems"]["ensemble_v2 (same subset)"] = S.rank_metrics(g, [ranks["ensemble_v2"][i] for i in sub], kb)
    # cross-era transfer: train only on IPC-era documents, test on BNS-era documents
    tr_old = [d for d in tr if era(d["date"]) == "old"]
    te_new = [d for d in te if era(d["date"]) == "new"]
    if tr_old and te_new:
        lr_old = S.TfidfLR(labels).fit(tr_old)
        out["cross_era_train_old_test_new"] = {
            "n_train": len(tr_old), "n_test": len(te_new),
            "tfidf_lr": S.rank_metrics([d["labels"] for d in te_new], [lr_old.rank(d["text"]) for d in te_new]),
            "dense_ft_crosscode": S.rank_metrics([d["labels"] for d in te_new], [ft.rank(d["text"]) for d in te_new]),
            "bm25": S.rank_metrics([d["labels"] for d in te_new], [bm.rank(d["text"]) for d in te_new])}
    # cross-code section retrieval on HELD-OUT mapping rows: BNS text → its IPC counterpart
    test_rows = [m for m in kb.mappings if split_of(m.old_id) == "test" and m.new_id and m.old_id in kb.by_id and m.new_id in kb.by_id]
    ipc_ids = [s.id for s in kb.statutes if s.code == "IPC" and s.text]
    if test_rows:
        from sentence_transformers import SentenceTransformer
        cc = {}
        ipc_txt = [f"{kb.by_id[i].title}. {kb.by_id[i].text[:600]}" for i in ipc_ids]
        q_txt = [f"{kb.by_id[m.new_id].title}. {kb.by_id[m.new_id].text[:600]}" for m in test_rows]
        gold_i = [ipc_ids.index(m.old_id) if m.old_id in ipc_ids else -1 for m in test_rows]
        from rank_bm25 import BM25Okapi
        from lexbridge.index.sparse import tokenize
        bmi = BM25Okapi([tokenize(t) for t in ipc_txt])
        def acc(rank_rows):
            a1 = np.mean([r[0] == g for r, g in zip(rank_rows, gold_i)])
            mrr = np.mean([1 / (list(r).index(g) + 1) if g in list(r[:50]) else 0 for r, g in zip(rank_rows, gold_i)])
            return {"Acc@1": round(float(a1), 4), "MRR": round(float(mrr), 4)}
        cc["bm25"] = acc([np.argsort(-bmi.get_scores(tokenize(q))) for q in q_txt])
        for name, path in (("minilm", S.BASE), ("minilm_ft_crosscode", str(S.FT_DIR))):
            m = SentenceTransformer(path, device="cpu")
            A = m.encode(ipc_txt, normalize_embeddings=True, batch_size=32)
            Q = m.encode(q_txt, normalize_embeddings=True, batch_size=32)
            cc[name] = acc([np.argsort(-(q @ A.T)) for q in Q])
        out["crosscode_section_retrieval_heldout_rows"] = {"n": len(test_rows), **cc}
    save({"labels": labels, "lr": lr}, "statute_lr.pkl")
    dump(out, "statute_id_eval.json")
    log("statute", json.dumps({k: (v.get("P@1"), v.get("R@5")) for k, v in out["systems"].items()}))


# --------------------------------------------------------------------------- 4. precedent retrieval
def stage_retrieval(kb, sp):
    from rank_bm25 import BM25Okapi
    from lexbridge.index.sparse import tokenize
    st = load("statute_lr.pkl")
    labels, lr = st["labels"], st["lr"]
    corpus = [d for d in S.build_docs(sp["train"] + sp["dev"], kb, labels) if era(d["date"]) == "old"]
    queries = [d for d in S.build_docs(sp["test"], kb, labels) if era(d["date"]) == "new"]
    freq = Counter(l for d in corpus for l in d["labels"])
    log("retrieval corpus (IPC-era)", len(corpus), "queries (BNS-era test)", len(queries))
    ft = S.DenseRanker(kb, labels, S.FT_DIR)
    base = S.DenseRanker(kb, labels)
    Cft, Cb = ft.embed_docs([d["text"] for d in corpus]), base.embed_docs([d["text"] for d in corpus])
    bm_raw = BM25Okapi([tokenize(" ".join(d["raw"].split()[:2500])) for d in corpus])
    bm_m = BM25Okapi([tokenize(d["text"]) for d in corpus])
    clabels = [set(d["labels"]) for d in corpus]
    cnums = [{(normalize_section(r.section), r.code) for r in extract_sections(d["raw"]) if r.code} for d in corpus]

    generic = {l for l, _ in freq.most_common(8)}  # 323/506/34-style labels shared by most cases

    def rel_labels(d):
        return (set(d["labels"]) - generic) or set(d["labels"])

    qnums_all = [{normalize_section(x.section) for x in extract_sections(q["raw"]) if x.code} for q in queries]
    cnums_any = [{n for n, _ in c} for c in cnums]
    systems = {k: [] for k in ("number_match (naive: same section numbers, act ignored)",
                               "bm25_raw_text", "bm25_masked", "dense_minilm", "dense_ft_crosscode",
                               "v2_facts_only: predicted offence filter + dense_ft",
                               "v2_with_citations: resolved+mapped ids + dense_ft")}
    for qi, q in enumerate(queries):
        qr = " ".join(q["raw"].split()[:400])
        bmm = bm_m.get_scores(tokenize(" ".join(q["text"].split()[:400])))
        nm = np.array([len(qnums_all[qi] & c) for c in cnums_any], dtype=float)
        systems["number_match (naive: same section numbers, act ignored)"].append(list(np.lexsort((-bmm, -nm))[:10]))
        systems["bm25_raw_text"].append(list(np.argsort(-bm_raw.get_scores(tokenize(qr)))[:10]))
        systems["bm25_masked"].append(list(np.argsort(-bmm)[:10]))
        qb = base.embed_docs([q["text"]])[0]
        qf = ft.embed_docs([q["text"]])[0]
        systems["dense_minilm"].append(list(np.argsort(-(Cb @ qb))[:10]))
        sf = Cft @ qf
        systems["dense_ft_crosscode"].append(list(np.argsort(-sf)[:10]))
        pred = set(S.rrf(lr.rank(q["text"]), ft.rank(q["text"]))[:1])
        hit = np.array([len(clabels[i] & pred) for i in range(len(corpus))], dtype=float)
        systems["v2_facts_only: predicted offence filter + dense_ft"].append(list(np.lexsort((-sf, -hit))[:10]))
        canon = set()
        for x in extract_sections(q["raw"]):
            if x.code in ("BNS", "IPC"):
                canon |= set(kb.canonical(f"{x.code}_{normalize_section(x.section)}"))
        hit2 = np.array([len(clabels[i] & (canon - generic)) * 10 + len(clabels[i] & canon) for i in range(len(corpus))], dtype=float)
        systems["v2_with_citations: resolved+mapped ids + dense_ft"].append(list(np.lexsort((-sf, -hit2))[:10]))

    def metrics(runs):
        p5, nd, coll = [], [], []
        for q, r in zip(queries, runs):
            ql = rel_labels(q)
            rel = [1.0 if ql & clabels[i] else 0.0 for i in r[:5]]
            p5.append(np.mean(rel))
            dcg = sum(v / np.log2(k + 2) for k, v in enumerate(rel))
            nrel = sum(bool(ql & c) for c in clabels)
            idcg = sum(1 / np.log2(k + 2) for k in range(min(5, nrel)))
            nd.append(dcg / idcg if idcg else 0)
            qn = {normalize_section(x.section) for x in extract_sections(q["raw"]) if x.code == "BNS"}
            c = 0
            for i in r[:5]:
                nums_i = {n for n, code in cnums[i] if code == "IPC"}
                hit = any(n in nums_i and f"IPC_{n}" not in kb.canonical(f"BNS_{n}") for n in qn)
                c += bool(hit and not (clabels[i] & set(q["labels"])))
            coll.append(c / 5)
        return {"P@5": round(float(np.mean(p5)), 4), "nDCG@5": round(float(np.mean(nd)), 4),
                "collision@5": round(float(np.mean(coll)), 4)}

    out = {"n_queries": len(queries), "n_corpus": len(corpus),
           "relevance": "corpus judgment shares a non-generic offence with the query (8 most frequent labels ignored unless nothing else), canonicalised across IPC/BNS",
           "generic_labels": sorted(generic),
           "collision@5": "share of top-5 that cite the query's BNS number as an IPC section meaning a different offence, and are not relevant",
           "caveat": "v2 filters read corpus judgments' own citations, which is also how relevance is defined. v2_facts_only sees a "
                     "masked query and must infer the offence; v2_with_citations uses the query's citations and is high by "
                     "construction: it shows what resolution + mapping buys over number matching, not a learned gain",
           "systems": {k: metrics(v) for k, v in systems.items()}}
    dump(out, "retrieval_eval.json")
    log("retrieval", json.dumps(out["systems"]))


# --------------------------------------------------------------------------- 5. end-to-end message → sections + mappings
E2E_SYS = R.PHI3_SYS


def build_messages(test_judgments, n: int):
    rng = random.Random(11)
    js = list(test_judgments)
    rng.shuffle(js)
    old, new = [], []
    for j in js:
        text = j.text[:80000]
        expl = [r for r in extract_sections(text) if r.code in CODES]
        rng.shuffle(expl)
        for r in expl[:3]:
            a, b = max(0, r.start - 220), r.end + 220
            w = text[a:b]
            refs = extract_sections(w)
            if not refs or len(refs) > 4 or any(x.code not in CODES for x in refs):
                continue
            gold = {}
            for x in refs:
                gold[normalize_section(x.section)] = x.code
            if len(set(gold)) != len(refs) and len({(normalize_section(x.section), x.code) for x in refs}) != len(set(gold)):
                continue
            msg = {"doc_id": j.doc_id, "date": j.date, "message": re.sub(r"\s+", " ", strip_codes(w)).strip(), "gold": gold}
            (new if era(j.date) == "new" else old).append(msg)
            break
        if len(old) >= n // 2 and len(new) >= n // 2:
            break
    return old[: n // 2] + new[: n - n // 2]


def _counterpart_nums(kb, sid):
    return {c.split("_")[1] for c in kb.counterparts(sid)}


def phi3_e2e(llm, kb, m, rag: bool):
    d = m["date"].isoformat() if m["date"] else "unknown"
    ctx = ""
    if rag:
        nums = sorted({normalize_section(x.section) for x in extract_sections(m["message"])})
        lines = []
        for n in nums:
            for code in ("IPC", "BNS", "CrPC", "BNSS", "IEA", "BSA"):
                sid = f"{code}_{n}"
                if kb.exists(code, n) or sid in kb.fwd or sid in kb.rev:
                    cp = ", ".join(c.replace("_", " ") for c in kb.counterparts(sid)[:2]) or "no mapping row"
                    lines.append(f"{code} {n}: {kb.title(sid)[:60]} | counterpart: {cp}")
        lines = lines[:16]
        ctx = ("REFERENCE (official mapping table and section headings):\n" + "\n".join(lines) +
               "\nJudgments dated before 1 July 2024 cite IPC/CrPC/IEA; later judgments may cite either.\n\n")
    p = (f"{ctx}MESSAGE (from a court judgment dated {d}; Act names were removed):\n{m['message']}\n\n"
         "For every section number in the MESSAGE give the Act it belongs to (IPC, CrPC, IEA, BNS, BNSS or BSA) and "
         "the corresponding section in the other code (old→new or new→old). Reply as JSON: "
         '{"sections": [{"section": "302", "act": "IPC", "counterpart": "BNS 103"}]}')
    out = llm.json(p, E2E_SYS, max_tokens=200).get("sections", [])
    preds = []
    for o in out if isinstance(out, list) else []:
        if not isinstance(o, dict):
            continue
        sm = re.search(r"\d{1,3}[A-Za-z]?", str(o.get("section", "")))
        if not sm:
            continue
        cp = re.search(r"\d{1,3}[A-Za-z]?", str(o.get("counterpart", "")))
        preds.append({"section": normalize_section(sm.group(0)), "code": parse_code(o.get("act")),
                      "counterparts": {normalize_section(cp.group(0))} if cp else set()})
    return preds


def table_e2e(kb, m, resolve):
    preds = []
    for s in resolve(m):
        sid = f"{s['code']}_{s['section']}" if s.get("code") else None
        preds.append({"section": s["section"], "code": s.get("code"),
                      "counterparts": _counterpart_nums(kb, sid) if sid else set()})
    return preds


def score_e2e(kb, msgs, preds):
    tot = code_ok = map_n = map_ok = found = 0
    n_pred = halluc = 0
    for m, P in zip(msgs, preds):
        nums_in_msg = {normalize_section(x.section) for x in extract_sections(m["message"])} | set(m["gold"])
        byn = {}
        for p in P:
            byn.setdefault(p["section"], p)
            n_pred += 1
            known = len(kb.sections.get(p["code"] or "", ())) > 100
            if p["section"] not in nums_in_msg or (known and not kb.exists(p["code"], p["section"])) or not p["code"]:
                halluc += 1
        for n, code in m["gold"].items():
            tot += 1
            p = byn.get(n)
            found += p is not None
            code_ok += bool(p and p["code"] == code)
            gid = f"{code}_{n}"
            gold_cp = _counterpart_nums(kb, gid)
            if gold_cp:
                map_n += 1
                map_ok += bool(p and p["code"] == code and p["counterparts"] and p["counterparts"] <= gold_cp)
    return {"messages": len(msgs), "gold_refs": tot, "detection_recall": round(found / tot, 4),
            "act_accuracy": round(code_ok / tot, 4), "mapping_accuracy": round(map_ok / max(map_n, 1), 4),
            "n_mapping_refs": map_n, "hallucinated_or_invalid_rate": round(halluc / max(n_pred, 1), 4)}


def stage_e2e(kb, sp):
    llm = Phi3()
    msgs = build_messages(sp["test"], N_E2E)
    log("e2e messages", len(msgs), Counter(era(m["date"]) for m in msgs))
    ml = load("resolver.pkl")
    rules = R.RuleResolver(kb, sp["train"])
    pipe = LexBridgeV2(kb, ml)

    def rules_resolve(m):
        out = []
        for x in extract_sections(m["message"]):
            ex = {"date": m["date"], "section": normalize_section(x.section), "left": m["message"][max(0, x.start - 300):x.start],
                  "phrase": m["message"][x.start:x.end], "right": m["message"][x.end:x.end + 300], "share": Counter()}
            out.append({"section": ex["section"], "code": x.code or rules.predict(ex)})
        return out

    def v2_resolve(m):
        return pipe.resolve(m["message"], m["date"])

    preds = {}
    t = {}
    for name, fn in [("phi3_zero_shot", lambda m: phi3_e2e(llm, kb, m, False)),
                     ("phi3_+_mapping_table_RAG (reviewer baseline)", lambda m: phi3_e2e(llm, kb, m, True)),
                     ("rules_lexbridge_v1_+_table", lambda m: table_e2e(kb, m, rules_resolve)),
                     ("lexbridge_v2", lambda m: table_e2e(kb, m, v2_resolve))]:
        t0 = time.time()
        preds[name] = [fn(m) for m in msgs]
        t[name] = round((time.time() - t0) / len(msgs), 3)
        log(name, "done", t[name], "s/msg")
    out = {"systems": {}}
    for name, P in preds.items():
        out["systems"][name] = {**score_e2e(kb, msgs, P), "seconds_per_message": t[name]}
        for e in ("old", "new"):
            idx = [i for i, m in enumerate(msgs) if era(m["date"]) == e]
            out["systems"][name][f"{e}_era"] = score_e2e(kb, [msgs[i] for i in idx], [P[i] for i in idx])
    out["phi3_failed_calls"] = getattr(llm, "failures", 0)
    out["examples"] = [{"message": m["message"][:400], "date": m["date"], "gold": m["gold"],
                        **{k: [(p["section"], p["code"], sorted(p["counterparts"])) for p in preds[k][i]] for k in preds}}
                       for i, m in enumerate(msgs[:8])]
    dump(out, "e2e_eval.json")
    log("e2e", json.dumps({k: (v["act_accuracy"], v["mapping_accuracy"], v["hallucinated_or_invalid_rate"])
                           for k, v in out["systems"].items()}))


# --------------------------------------------------------------------------- 6. demo of the full pipeline
def stage_demo(kb, sp):
    llm = Phi3()
    ml = load("resolver.pkl")
    st = load("statute_lr.pkl")
    ft = S.DenseRanker(kb, st["labels"], S.FT_DIR)
    ranker = lambda text: S.rrf(st["lr"].rank(text), ft.rank(text))
    pipe = LexBridgeV2(kb, ml, ranker, None, llm)
    from datetime import date
    demos = [
        ("The accused was charged u/s 302 r/w 34 for stabbing the deceased to death.", date(2024, 3, 10), None),
        ("FIR registered under Sections 103 and 3(5) for murder committed in furtherance of common intention.", date(2024, 9, 2), None),
        ("Petitioner seeks bail; charged u/s 420, 467 and 471 for forging documents to cheat the bank.", date(2023, 5, 1), date(2024, 8, 1)),
        ("The accused induced the complainant to transfer money by promising a job and never returned it.", date(2025, 1, 15), None),
    ]
    out = []
    for msg, od, cd in demos:
        r = pipe.analyze(msg, od, cd, explain=True)
        out.append(r)
    dump(out, "demo_outputs.json")
    log("demo", [[(s["code"], s["section"], [x["new"] for x in s["mapping"]["rows"]]) for s in r["sections"]] for r in out])


STAGES = {"analytics": stage_analytics, "resolver": stage_resolver, "statute": stage_statute,
          "retrieval": stage_retrieval, "e2e": stage_e2e, "demo": stage_demo}

if __name__ == "__main__":
    want = sys.argv[1:] or list(STAGES)
    kb, sp = setup()
    for s in want:
        log("=== stage", s)
        STAGES[s](kb, sp)
    log("all done")
