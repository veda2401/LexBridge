"""LexBridge v2 pipeline: message in → sections, governing act, old⇄new mapping, precedents, explanation out.

  [1] normalise text                         (rules)
  [2] section-mention extraction             (regex NER)
  [3] code resolution                        (learned: MLResolver, masked-code supervision)
  [3b] no section in the message → statute identification (learned: TF-IDF LR + cross-code MiniLM, RRF)
  [4] governing act from the offence date    (rule: 1 July 2024)
  [5] old⇄new mapping                        (table lookup; suspect rows flagged)
  [6] precedents                             (filter by cited offence → rank with cross-code MiniLM)
  [7] validator                              (every section must exist in its act; low confidence → ambiguous)
  [8] explanation                            (phi3:mini, optional; numbers are checked against [3]–[5])
Section numbers and mappings in the output never come from the LLM.
"""
from __future__ import annotations

import pickle
import re
import unicodedata
from datetime import date

from ..nlp.section_ner import extract_sections, find_code_mentions
from ..schemas import normalize_section
from .common import FAMILY, KB, OUT, TRANSITION, Counter, era

AMBIGUOUS_BELOW = 0.6
SUBSTANTIVE = {"old": "IPC", "new": "BNS"}

LEGAL_UNIGRAMS = {
    "ipc", "bns", "crpc", "bnss", "bsa", "iea", "pocso", "ndps", "uapa", "pmla",
    "sanhita", "adhiniyam", "u/s", "r/w",
    "offence", "offences", "offense", "offenses", "crime", "crimes", "criminal", "penal", "statute", "statutes", "statutory",
    "murder", "murdered", "murders", "homicide", "kill", "killed", "killing", "poison", "poisoned",
    "theft", "thief", "thieves", "stole", "stolen", "steal", "stealing", "snatch", "snatching", "robbery", "robbed", "dacoity", "extortion",
    "cheat", "cheating", "cheated", "fraud", "fraudulent", "defraud", "deceive", "deception", "deceit", "dishonest", "dishonestly",
    "misappropriation", "breach of trust", "forgery", "forged", "counterfeit",
    "hurt", "hurting", "grievous", "assault", "assaulted", "battery", "injury", "injured", "wound", "wounded", "acid",
    "kidnap", "kidnapped", "kidnapping", "abduct", "abducted", "abduction", "ransom", "hostage",
    "rape", "raped", "sexual", "molest", "molestation", "modesty", "voyeurism", "stalk", "stalking",
    "cruelty", "harass", "harassment", "matrimonial", "dowry", "suicide", "abet", "abetment",
    "defame", "defamed", "defamation", "intimidate", "intimidation", "threat", "threatened", "threatening",
    "conspiracy", "conspired", "common intention", "joint liability", "accomplice", "trespass", "housebreaking", "mischief",
    "riot", "rioting", "affray", "unlawful assembly", "mob", "lynching", "sedition", "sovereignty", "blasphemy",
    "bail", "bailable", "non-bailable", "anticipatory", "surety", "remand", "custody", "arrest", "arrested", "arresting",
    "detain", "detention", "warrant", "summons", "seizure", "confession", "admissibility",
    "quash", "quashing", "fir", "chargesheet", "prosecution", "accused", "victim",
    "complainant", "magistrate", "judge", "judges", "judiciary", "police",
    "discharge", "acquittal", "conviction", "sentence", "sentencing", "punish", "punishment", "imprisonment",
    "community service", "probation", "parole", "furlough", "habeas corpus", "mens rea", "actus reus", "jurisprudence"
}

LEGAL_PHRASES = [
    r"\b(section|sec|u/s|§)\s*\d+[a-z]?\b",
    r"\b\d{1,4}[a-z]?\s*(ipc|bns|crpc|bnss|bsa|iea)\b",
    r"\barticle\s*2[01]\b",
    r"\bbare\s*act\b",
    r"\bpenal\s*code\b",
    r"\bcriminal\s*law\b",
    r"\bhigh\s*court\b",
    r"\bsupreme\s*court\b",
    r"\bsessions\s*court\b",
    r"\belectronic\s*evidence\b",
    r"\belectronic\s*record\b",
    r"\bvaluable\s*security\b",
    r"\bdelivery\s*of\s*property\b",
    r"\bwrongful\s*(loss|gain)\b",
    r"\breligious\s*feelings\b",
    r"\bhate\s*speech\b"
]


def is_legal_domain(text: str) -> bool:
    t = text.lower()
    for pattern in LEGAL_PHRASES:
        if re.search(pattern, t):
            return True
    words = set(re.findall(r"[a-z]+", t))
    if words & LEGAL_UNIGRAMS:
        return True
    return False


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"[‐-―]", "-", t)
    t = re.sub(r"(?i)\bu\s*/\s*s\b\.?", "u/s", t)
    t = re.sub(r"(?i)\br\s*/\s*w\b\.?", "r/w", t)
    t = re.sub(r"(?i)\bI\s*\.\s*P\s*\.\s*C\b\.?", "IPC", t)
    t = re.sub(r"(?i)\bCr\s*\.\s*P\s*\.\s*C\b\.?", "CrPC", t)
    t = re.sub(r"(?i)\bB\s*\.\s*N\s*\.\s*S\b\.?(?!\s*S)", "BNS", t)
    return re.sub(r"[ \t]+", " ", t)


class LexBridgeV2:
    def __init__(self, kb: KB, resolver, statute_ranker=None, precedent=None, llm=None):
        self.kb, self.resolver, self.ranker, self.precedent, self.llm = kb, resolver, statute_ranker, precedent, llm

    # ------------------------------------------------------------------ [3]
    def resolve(self, text: str, doc_date: date | None) -> list[dict]:
        refs = extract_sections(text)
        if not refs:
            return []
        mentions = Counter(m.code for m in find_code_mentions(text))
        out, todo = [], []
        for r in refs:
            sec = normalize_section(r.section)
            if r.code:
                out.append({"section": sec, "code": r.code, "confidence": 0.99, "method": "explicit", "raw": r.raw})
            else:
                ex = {"doc_id": "q", "date": doc_date, "section": sec, "gold": None, "mode": "query",
                      "left": text[max(0, r.start - 300):r.start], "phrase": text[r.start:r.end],
                      "right": text[r.end:r.end + 300], "share": mentions}
                todo.append((len(out), ex, r.raw))
                out.append(None)
        if todo:
            probs = self.resolver.predict_proba([e for _, e, _ in todo])
            for (i, ex, raw), p in zip(todo, probs):
                ranked = sorted(p.items(), key=lambda kv: -kv[1])
                # validator: drop readings whose section does not exist in that act
                valid = [(c, q) for c, q in ranked if self._exists(c, ex["section"]) is not False] or ranked
                code, conf = valid[0]
                alt = valid[1][0] if len(valid) > 1 else None
                out[i] = {"section": ex["section"], "code": code, "confidence": round(float(conf), 3),
                          "method": "ml_resolver", "raw": raw,
                          "ambiguous": bool(conf < AMBIGUOUS_BELOW), "alternative": alt if conf < AMBIGUOUS_BELOW else None}
        seen, uniq = set(), []
        for o in out:
            if (o["section"], o["code"]) not in seen:
                seen.add((o["section"], o["code"]))
                uniq.append(o)
        return uniq

    def _exists(self, code: str, sec: str):
        known = len(self.kb.sections.get(code, ())) > 100
        return self.kb.exists(code, sec) if known else None

    # ------------------------------------------------------------------ [5]
    def mapping(self, sid: str) -> dict:
        code = sid.split("_")[0]
        if code in ("IPC", "BNS", "IEA", "BSA", "CrPC", "BNSS"):
            olds = [sid] if FAMILY[code] == "old" else [m.old_id for m in self.kb.rev.get(sid, [])]
        else:
            olds = []
        rows = []
        for o in olds:
            m = self.kb.fwd.get(o)
            if m:
                rows.append({"old": m.old_id, "new": m.new_id + (m.new_subsection or "") if m.new_id else None,
                             "change_type": m.change_type.value, "title": m.title,
                             "mapping_check": "suspect" if m.old_id in self.kb.suspect else "consistent"})
        return {"section": sid, "rows": rows, "found": bool(rows)}

    # ------------------------------------------------------------------ main
    def analyze(self, message: str, offence_date: date | None = None, case_date: date | None = None,
                explain: bool = False, k_precedents: int = 5) -> dict:
        text = normalise(message)
        sections = self.resolve(text, offence_date or case_date)
        identified = []
        gov = era(offence_date)
        is_ood = False
        if not sections:
            if not is_legal_domain(text):
                is_ood = True
            elif self.ranker is not None:
                identified = self.ranker(text)[:3]
                for l in identified:  # labels are canonical IPC ids; show them in the governing act
                    sid = l
                    if gov == "new":
                        sid = next(iter(self.kb.counterparts(l)), l)
                    code, sec = sid.split("_", 1)
                    if any(s["code"] == code and s["section"] == re.sub(r"\(.*", "", sec) for s in sections):
                        continue  # IPC 415 and 420 both map to BNS 318
                    sections.append({"section": re.sub(r"\(.*", "", sec), "code": code, "confidence": None,
                                     "method": "statute_identification", "raw": "", "canonical_offence": l})
        governing = {"substantive": SUBSTANTIVE.get(gov, "unknown (no offence date)"),
                     "procedure": ("CrPC" if era(case_date) == "old" else "BNSS") if case_date else "unknown",
                     "rule": f"offence before {TRANSITION} → IPC; on/after → BNS"}
        for s in sections:
            sid = f"{s['code']}_{s['section']}"
            s["title"] = self.kb.title(sid)
            s["exists_in_act"] = self._exists(s["code"], s["section"])
            s["mapping"] = self.mapping(sid)
        precedents = self.precedent(text, sections, k_precedents) if self.precedent else []
        out = {"input": message, "sections": sections, "governing_law": governing, "precedents": precedents,
               "is_out_of_domain": is_ood}
        if explain and self.llm is not None:
            out["explanation"], out["explanation_check"] = self._explain(out)
        return out

    def _explain(self, out: dict) -> tuple[str, dict]:
        facts = []
        for s in out["sections"]:
            rows = "; ".join(f"{r['old']} ⇄ {r['new']} ({r['change_type']})" for r in s["mapping"]["rows"])
            facts.append(f"- {s['code']} {s['section']} ({s['title']}): {rows or 'no mapping row'}")
        p = ("Using ONLY the facts below, write 3 short sentences for a lawyer explaining which sections apply "
             "and how the old and new section numbers correspond. Do not add any section number that is not "
             f"listed.\n\nGOVERNING LAW: {out['governing_law']['substantive']}\nSECTIONS:\n" + "\n".join(facts))
        text = self.llm.complete(p, max_tokens=160)
        allowed = set()
        for s in out["sections"]:
            allowed.add(s["section"])
            for r in s["mapping"]["rows"]:
                allowed |= {r["old"].split("_")[1], (r["new"] or "_").split("_")[1].split("(")[0]}
        body = re.sub(r"(?m)^\s*\d{1,2}[.)]\s", " ", text)       # list markers "1." / "2)"
        body = re.sub(r"\(\s*\d{1,2}\s*\)", " ", body)            # sub-clauses "(5)"
        nums = set(re.findall(r"(?<![\d.(])(\d{1,3}[A-Z]?)(?![\d)])", body))
        nums = {n for n in nums if not re.fullmatch(r"20\d\d|19\d\d", n)}
        bad = sorted(nums - {a.upper() for a in allowed if a})
        return text.strip(), {"numbers_not_in_structured_output": bad, "ok": not bad}


def save(obj, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "wb") as f:
        pickle.dump(obj, f)


def load(name: str):
    with open(OUT / name, "rb") as f:
        return pickle.load(f)
