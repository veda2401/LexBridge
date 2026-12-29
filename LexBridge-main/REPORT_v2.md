# LexBridge v2: new pipeline, evaluation and results

Run on 22 Nov 2026 with real data: 2,945 eCourts judgments (1,490 decided before 1 July 2024, 1,452 on or
after), official India Code statute texts, and the 562-row HF IPC→BNS mapping table. The only LLM used is
**phi3:mini** (3.8B, Q4, through Ollama), at temperature 0.

> Not legal advice. The mapping table is third-party and only automatically checked (508 consistent, 34 suspect,
> 28 unchecked). The gold labels below are what judges wrote, not labels from a legal expert.

---

## 1. What the pipeline does

**Input:** a message (a sentence from an FIR, a judgment or a question), plus an optional offence date and
case-start date.
**Output:** each section mentioned, the act it belongs to, its old⇄new counterpart with change type, the governing
law, related precedents and a short explanation.

```
message
  │
  ▼
[1] Normalise text                    rules       "U / S 302 r / w 34 I. P. C." → "u/s 302 r/w 34 IPC"
[2] Section-mention extraction        regex NER   302, 34, 498-A, 103(1), "302/34", lists
[3] Code resolution                   LEARNED     logistic regression: TF-IDF of the context window + per-act features
                                                  (section exists in that act, heading similarity, P(act | number),
                                                  P(act | number, era), nearest act mention, document act share,
                                                  procedure/evidence cues). Trained with masked-code supervision.
[3b] No section number in the message LEARNED     statute identification: TF-IDF + one-vs-rest LR over 126 offences,
                                                  fused with cross-code fine-tuned MiniLM
[4] Governing law                     rule        offence date vs 1 July 2024 → IPC or BNS; case date → CrPC or BNSS
[5] Old ⇄ new mapping                 lookup      mapping table only; suspect rows flagged
[6] Precedents                        LEARNED     filter by the resolved or predicted offence → rank with cross-code MiniLM
[7] Validator                         rules       a reading whose section does not exist in that act is rejected;
                                                  confidence < 0.6 → "ambiguous" + the alternative reading
[8] Explanation                       phi3:mini   optional; writes prose only. Every number in it is checked against [3]–[5]
```

**Section numbers and mappings never come from the LLM.** That's how the design removes hallucinated sections:
the LLM has no way to produce a section number in the output.

| Task | Old pipeline (v1) | New pipeline (v2) |
|---|---|---|
| Which act is "Section 302"? | 6 hand-written rules | Learned classifier (masked-code supervision) |
| Facts → offence | BM25 over 3–6 word titles + LLM picks | Supervised TF-IDF LR + fine-tuned embeddings; LLM optional, restricted to candidates |
| Old⇄new mapping | Graph hop + LLM writes the numbers | Table lookup; numbers inserted by code |
| Verification | LLM judges LLM | Existence check + number check on the explanation |
| Precedents | BM25 + dense + graph, collision filter after search | Filter by offence first, then rank with cross-code embeddings |

Code: `src/lexbridge/v2/` (`common.py`, `resolver_ml.py`, `statute_id.py`, `pipeline.py`, `analytics.py`), runner
`scripts/v2_run.py`, ablation `scripts/v2_ablate_resolver.py`, tables `scripts/v2_report.py`, tests
`tests/test_v2_pipeline.py`.

---

## 2. How data leakage and circularity are avoided

| Risk | Control |
|---|---|
| The same judgment in train and test | Split by **document** (md5 of the id: 70 / 10 / 20). Exact-duplicate texts are removed before splitting. The split is asserted disjoint. |
| Gold labels produced by our own system (the v1 problem) | Gold = the act or section **the judge wrote** ("Section 302 **IPC**"). The system under test sees the text with that act name deleted (`one`), or with **every** act name in the document deleted (`hard`). |
| Learned statistics seeing test data | P(act \| number) priors, TF-IDF vocabularies, classifiers and the fine-tuned MiniLM are fit on **train documents only**. Training rows use leave-one-out priors, so a row's own label never feeds its prior. |
| Hyper-parameters tuned on test | The LR's C value is picked on the dev split. |
| Facts → offence reading the answer | Every section reference and act name is masked from the input text. |
| Cross-code embedding test pairs used in training | Mapping rows are split by IPC id; the held-out rows are never used for fine-tuning. |
| Retrieval relevance defined by the same signal the system uses | Stated openly: the v2 offence filter reads corpus judgments' citations, which also define relevance. The facts-only variant must still infer the offence from a masked query. The with-citations variant is high **by construction** and is reported only to show what resolution + mapping buy over number matching. |

---

## 3. Results

### 3.1 Text analytics: is the problem real?

| Finding | Value |
|---|---|
| Section mentions in 2,945 judgments | 24,645 |
| Mentions that name **no act** ("u/s 302") | **28.7%** |
| …of which the number exists in **both** IPC and BNS | **80.1%** |
| Judgments with at least one unlabelled mention | 56.5% |
| Section numbers present in both IPC and BNS | 353, of which **346** mean a different offence |
| IPC still cited after the transition | e.g. Apr 2025: IPC 34 citations vs BNS 120 (old offences are still tried under IPC) |

NMF topic modelling of the masked judgment text separates mostly by **court and region** (Patna, Madhya Pradesh,
Assam, Orissa), and topic shares shift strongly between eras. So the eras come from different court mixes.
§3.7 tests whether this confound affects the results.

### 3.2 Code resolution: which act does a section number belong to? (test: 2,174 citations from 567 unseen judgments)

| System | Accuracy (hard) | Macro-F1 | Acc. on numbers in both IPC & BNS | Acc. on BNS/BNSS/BSA |
|---|---|---|---|---|
| Date only (era → most common act) | 0.749 | 0.335 | 0.902 | 0.786 |
| LexBridge v1 rules (C1) | 0.871 | 0.756 | 0.867 | 0.876 |
| **LexBridge v2 learned resolver** | **0.982** | **0.880** | **0.980** | **0.986** |
| phi3:mini zero-shot (150-row subset) | 0.507 | 0.387 | 0.608 | 0.672 |
| v2 on the same 150 rows | 0.987 | 0.979 | 0.990 | 0.985 |

The `one` setting (only this citation's act name removed) gives the same picture: v2 0.980, rules 0.870,
phi3 0.487.

**Ablation (hard setting): where the accuracy comes from**

| Features | Accuracy |
|---|---|
| Full model | **0.982** |
| Structured features only | 0.971 |
| P(act \| number) prior only | 0.946 |
| Prior + era | 0.964 |
| Full minus priors | 0.942 |
| TF-IDF context only | 0.782 |

Most of the signal is the corpus statistic P(act \| number) learned from judges' explicit citations. The context
features remove about two-thirds of the remaining errors (5.4% → 1.8%). That's an honest, defensible finding: the
learned model beats hand-written rules mostly by **learning the corpus distribution**, which rules can't encode.

### 3.3 Statute identification: facts → offence (126 offences, 487 unseen judgments, all section numbers masked)

| System | P@1 | R@5 | MRR | Invented / non-existent sections |
|---|---|---|---|---|
| BM25 vs statute text | 0.107 | 0.095 | 0.207 | 0 |
| MiniLM (general) | 0.121 | 0.122 | 0.233 | 0 |
| MiniLM fine-tuned cross-code | 0.234 | 0.189 | 0.363 | 0 |
| **TF-IDF + LR (supervised)** | **0.518** | **0.409** | **0.624** | 0 |
| v2 ensemble (LR + fine-tuned MiniLM, RRF) | 0.456 | 0.342 | 0.580 | 0 |
| phi3:mini zero-shot (100 docs) | 0.220 | 0.134 | 0.290 | **8.7% non-existent, 31.9% outside the offence list** |
| phi3:mini choosing from v2's top 10 | 0.440 | 0.347 | 0.530 | 0 |
| v2 ensemble on the same 100 docs | 0.430 | 0.328 | 0.546 | 0 |

- **Cross-era (train on IPC-era only, test on BNS-era):** TF-IDF LR P@1 0.465, fine-tuned MiniLM 0.257, BM25 0.097.
  The model transfers across the code change because the labels are canonicalised offences, not raw numbers.
- **Held-out mapping rows (BNS text → IPC counterpart, n=91):** BM25 0.615, MiniLM 0.582, fine-tuned MiniLM 0.615
  Acc@1. Fine-tuning gave only a small gain here.
- Restricting phi3 to a candidate list **doubles** its P@1 and removes every invented section. That's the case
  for using the LLM only as a constrained chooser.

### 3.4 Cross-code precedent retrieval (226 BNS-era queries → 1,099 IPC-era judgments)

| System | P@5 | nDCG@5 | Collision@5 |
|---|---|---|---|
| **Naive number matching** (same section numbers, act ignored) | 0.200 | 0.205 | **0.162** |
| BM25 raw text | 0.201 | 0.202 | 0.000 |
| BM25 masked text | 0.196 | 0.198 | 0.000 |
| MiniLM (general) | 0.123 | 0.123 | 0.000 |
| MiniLM fine-tuned cross-code | 0.177 | 0.186 | 0.002 |
| **v2, facts only** (predicted offence filter + fine-tuned MiniLM) | **0.290** | **0.298** | 0.003 |
| v2 with citations (resolved + mapped ids) | 0.924 | 1.000 | 0.000 (by construction, see §2) |

Collision@5 is the share of the top 5 that cite the query's BNS number as an IPC section meaning a **different
offence**. Number matching makes that mistake in 16% of its results, which is the problem LexBridge targets,
now measured. Cross-code fine-tuning raised MiniLM from 0.123 to 0.177.

### 3.5 End to end: message → sections + act + old⇄new mapping (150 unseen messages, act names removed)

| System | Detection recall | Act accuracy | Mapping accuracy | Hallucinated / invalid | Seconds / message |
|---|---|---|---|---|---|
| phi3:mini zero-shot | 0.522 | 0.290 | 0.042 | 0.375 | 4.7 |
| **phi3:mini + mapping-table RAG** (the reviewer's baseline) | 0.779 | 0.316 | 0.420 | 0.082 | 7.5 |
| LexBridge v1 rules + table | 0.963 | 0.849 | 0.871 | 0.019 | 0.001 |
| **LexBridge v2** | **0.963** | **0.926** | **0.933** | **0.000** | **0.003** |

By era of the judgment:

| System | Act acc. (pre-2024) | Act acc. (post-2024) | Mapping acc. (post-2024) |
|---|---|---|---|
| phi3 + mapping-table RAG | 0.590 | **0.052** | 0.067 |
| v1 rules + table | 0.910 | 0.802 | 0.809 |
| **v2** | 0.918 | **0.934** | **0.944** |

7 of the 150 RAG calls failed after 3 retries (Ollama HTTP 500, likely context limits) and count as empty
answers. Even counting those as correct, the RAG baseline would stay far below v2.

### 3.6 Answer to the reviewer: "why not just a mapping table + an LLM with RAG?"

That system was built and measured (§3.5). With phi3:mini it gets the act right **32%** of the time overall, and
only **5%** of the time on post-2024 judgments: it almost always assumes IPC. Its mappings are right 42% of the
time, and 8% of its outputs are invalid. LexBridge v2 gets **93% / 93% / 0%** at about 2,500× less time per
message.

What makes the difference is the learned code resolver. The mapping table is useless until each "302" is resolved
to the right act, and that step is a text classification problem. The new pipeline solves it with a trained
model, not a prompt.

---

### 3.7 Is the era signal really "which High Court"? (per-court check)

The `court` field in the source data is empty, so the court is read from the eCourts CNR prefix in each document
id (BRHC = Patna, MPHC = Madhya Pradesh, …). Several courts appear in only one era: Madhya Pradesh, Bombay and
Gujarat are IPC-era only. **Patna has both eras in bulk (522 old / 933 new)**, so it is the controlled setting:
same court, different era. The split and the leakage rules are the same as above. Script:
`scripts/v2_court_confound.py`, output `results/v2/court_confound.json`.

**Code resolver (hard setting).** Knowing the court doesn't help.

| System | Accuracy |
|---|---|
| Court only (majority act per court) | 0.518 |
| Date only | 0.749 |
| Court + era | 0.749 (identical to date only) |
| Number + era lookup | 0.964 |
| Number + court + era lookup | 0.946 (adding court makes it *worse*) |
| **v2 learned resolver** | **0.982** |

| Patna test citations | Trained with Patna | **Trained without any Patna judgment** |
|---|---|---|
| All (n=1,066) | 0.985 | **0.970** |
| IPC era (n=401) | 0.985 | 0.985 |
| BNS era (n=665) | 0.985 | 0.961 |

Per court × era cell (14 cells with ≥30 citations), v2 ranges from 0.940 to 1.000, and the date baseline from
0.517 to 0.921. The resolver isn't learning "which court". Trained on other courts only, it loses 1.5 points on
an unseen court.

**Statute identification (TF-IDF LR).** There is a real court effect here.

| Setting | P@1 |
|---|---|
| Patna test docs, trained on all courts | 0.549 |
| Patna test docs, **trained without Patna** | **0.443** (−10.6 pts) |

The learned offence vocabulary is partly court-specific: place names, standard bail-order phrasing, and the
Bihar excise/liquor cases that dominate Patna. Report 0.44–0.47 (leave-court-out / cross-era), not 0.52, as the
figure to expect on a new court.

**Era transfer with the court held fixed** (Patna only, 354 training docs per era):

| Train → test | P@1 | MRR |
|---|---|---|
| IPC-era → IPC-era | 0.474 | 0.612 |
| IPC-era → **BNS-era** | 0.483 | 0.586 |
| BNS-era → BNS-era | 0.564 | 0.620 |
| BNS-era → **IPC-era** | 0.217 | 0.299 |

Training on IPC-era judgments transfers to BNS-era judgments from the same court with almost no loss: 0.483 P@1
versus 0.564 for a model trained on BNS-era judgments. The cross-era result in §3.3 therefore isn't a court
artefact. The reverse direction drops sharply because, within Patna, the post-2024 sample is narrower:
anticipatory bail and excise cases rise from 3% to 12% of documents (NMF on Patna alone), while trial and
appeal topics fall.

**Probes on masked text** (TF-IDF + LR, same split):

| Predict … from masked text | Accuracy | Majority class |
|---|---|---|
| Court (11 courts with ≥50 docs) | 0.993 | 0.527 |
| Era, all courts | 0.920 | 0.504 |
| Era, **Patna only** | 0.929 | 0.645 |

The court can be read almost perfectly from the text, so any text model can learn court cues. Era stays readable
inside a single court, though. The era difference is real (language and case mix after 2024), not just a change
of court. The probe can't separate *legal-language* change from *case-mix* change.

## 4. Example output (from `results/v2/demo_outputs.json`)

| Message | Date | Output |
|---|---|---|
| "charged u/s 302 r/w 34 for stabbing the deceased" | offence 10 Mar 2024 | IPC 302 → BNS 103 (conf 0.997); IPC 34 → BNS 3(5); governing law **IPC** |
| "FIR under Sections 103 and 3(5) for murder…" | offence 2 Sep 2024 | **BNS** 103 ← IPC 302; BNS 3 ← IPC 34; governing law **BNS** |
| "bail; charged u/s 420, 467 and 471 for forging…" | offence 2023, case 2024 | IPC 420 → BNS 318(4); 467 → 338; 471 → 340; substantive law IPC, procedure **BNSS** |
| "induced the complainant to transfer money by promising a job…" (no section number) | offence 2025 | statute identification → BNS 318 (cheating, ← IPC 415/420), BNS 316 (← IPC 409) |

The explanation check flagged one phi3 explanation that mentioned a section number ("BNS 3") not in the
structured output, so the guard works as intended.

---

## 5. Limitations (state these in the paper)

1. **No human gold labels yet.** Labels are what judges explicitly wrote: independent of the system, but not
   expert-verified. Easier mentions (where the judge named the act) may differ from truly ambiguous ones. A
   100-message human-labelled set with κ is still the best addition.
2. **Court effects** (§3.7). The code resolver is robust to court: 0.970 on Patna when trained without any
   Patna judgment. Statute identification is not: P@1 drops from 0.549 to 0.443 on an unseen court. Within one
   court, the era shift is real, but its two causes (legal language vs case mix) can't be separated with this
   sample.
3. **Mapping change types come from the source table.** For example, IPC 302 → BNS 103 is marked "identical"
   although BNS 103 adds a mob-lynching clause. Change-type classification wasn't evaluated, because no
   independent gold exists.
4. **CrPC text is an unusable OCR scan**, so CrPC↔BNSS mappings and CrPC section-existence checks are missing.
5. **Only phi3:mini was tested as the LLM.** A larger LLM would likely narrow the gap in §3.5. That can't be
   tested on this machine.
6. phi3 baselines ran on subsets (100–150 items) because of CPU/RAM limits; the learned models ran on the full test sets.
7. The v2 statute-identification ensemble was fixed before testing. TF-IDF LR alone turned out better on test
   (0.518 vs 0.456). Pick between them on the dev split rather than switching on test numbers.

---

## 6. How to reproduce

```bash
python scripts/fetch_indiacode.py && python scripts/fetch_judgments.py 1500 1500 0,1,2,3,4,5,6,7
```

```bash
PYTHONPATH=src LEXBRIDGE_CONFIG=configs/config.real.yaml python -c "from lexbridge.resources import ingest; from lexbridge.config import get_config; ingest(get_config().path('processed'), use_network=False)"
```

```bash
PYTHONPATH=src python scripts/v2_run.py analytics resolver statute retrieval e2e demo
```

```bash
PYTHONPATH=src python scripts/v2_ablate_resolver.py && PYTHONPATH=src python scripts/v2_court_confound.py && python scripts/v2_report.py
```

Ollama with `phi3:mini` must be running on `localhost:11434`. phi3 answers are cached in
`results/v2/phi3_cache.jsonl`, so reruns give identical numbers. All raw numbers are in `results/v2/*.json`, and
the auto-generated tables are in `results/v2/RESULTS_TABLES.md`.
