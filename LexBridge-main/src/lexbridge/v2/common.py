"""Shared pieces for LexBridge v2: knowledge base, leak-free document splits, masking, phi3 client.

Leakage rules used everywhere in v2:
  * Judgments are split by document id (hash) into train / dev / test. Nothing learned (priors, TF-IDF
    vocabularies, classifiers, fine-tuned embeddings) ever sees a dev/test document.
  * Gold labels come from what the judge wrote (explicit "Section 302 IPC"); the system under test only
    sees text where those code names / section numbers are masked.
  * Statute texts and the mapping table are public reference knowledge, not test labels.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..ingest.statutes import load_jsonl
from ..nlp.section_ner import CODE_RE, extract_sections, find_code_mentions
from ..schemas import Judgment, SectionMapping, StatuteSection, normalize_section

ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed_real"
OUT = ROOT / "results" / "v2"
TRANSITION = date(2024, 7, 1)
CODES = ["IPC", "CrPC", "IEA", "BNS", "BNSS", "BSA"]
FAMILY = {"IPC": "old", "CrPC": "old", "IEA": "old", "BNS": "new", "BNSS": "new", "BSA": "new"}
AUX = {"IPC_34", "BNS_3"}  # common intention: attaches to every offence, not an offence itself


# --------------------------------------------------------------------------- knowledge base
class KB:
    """Statutes + mapping table (only rows that passed the automatic text check, plus unchecked ones)."""

    def __init__(self, processed: Path = PROCESSED):
        self.statutes: list[StatuteSection] = load_jsonl(processed / "statutes.jsonl", StatuteSection)
        self.mappings: list[SectionMapping] = load_jsonl(processed / "mappings.jsonl", SectionMapping)
        self.by_id = {s.id: s for s in self.statutes}
        self.sections: dict[str, set[str]] = {}
        for s in self.statutes:
            self.sections.setdefault(s.code, set()).add(normalize_section(s.section))
        suspect = set()
        vf = processed / "mapping_verification.csv"
        if vf.exists():
            import csv
            for r in csv.DictReader(open(vf, encoding="utf-8")):
                if r.get("status") == "suspect":
                    suspect.add(r.get("old", ""))
        self.suspect = suspect
        self.fwd: dict[str, SectionMapping] = {m.old_id: m for m in self.mappings}
        self.rev: dict[str, list[SectionMapping]] = {}
        for m in self.mappings:
            if m.new_id:
                self.rev.setdefault(m.new_id, []).append(m)

    def exists(self, code: str, sec: str) -> bool:
        return normalize_section(sec) in self.sections.get(code, set())

    def title(self, sid: str) -> str:
        s = self.by_id.get(sid)
        if s and s.title:
            return s.title
        m = self.fwd.get(sid) or (self.rev.get(sid) or [None])[0]
        return m.title if m else ""

    def counterparts(self, sid: str) -> list[str]:
        if sid in self.fwd:
            n = self.fwd[sid].new_id
            return [n] if n else []
        return [m.old_id for m in self.rev.get(sid, [])]

    def canonical(self, sid: str) -> list[str]:
        """Offence identity across the transition, expressed as IPC ids (BNS_103 → IPC_302)."""
        code = sid.split("_")[0]
        if code == "IPC":
            return [sid]
        if code == "BNS":
            return [m.old_id for m in self.rev.get(sid, [])]
        return []

    def change_type(self, old_id: str) -> str:
        m = self.fwd.get(old_id)
        return m.change_type.value if m else "unknown"


# --------------------------------------------------------------------------- splits
def split_of(doc_id: str) -> str:
    h = int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "dev" if h < 80 else "test"


def load_judgments(processed: Path = PROCESSED) -> list[Judgment]:
    js = load_jsonl(processed / "judgments.jsonl", Judgment)
    # Exact-duplicate texts (same judgment uploaded twice) must not straddle splits: keep the first copy.
    seen, out = set(), []
    for j in js:
        key = hashlib.md5(re.sub(r"\s+", " ", j.text[:5000]).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(j)
    return out


def era(d: date | None) -> str:
    return "unknown" if d is None else ("old" if d < TRANSITION else "new")


# --------------------------------------------------------------------------- masking
def strip_codes(text: str) -> str:
    """Remove every code name (IPC, Indian Penal Code, BNS, Cr.P.C., ...)."""
    return CODE_RE.sub(" ", text)


def mask_sections(text: str) -> str:
    """Remove every section reference and code name: what is left is facts and reasoning."""
    refs = extract_sections(text)
    out, last = [], 0
    for r in refs:
        if r.start < last:
            continue
        out.append(text[last:r.start])
        out.append(" [SEC] ")
        last = r.end
    out.append(text[last:])
    t = strip_codes("".join(out))
    t = re.sub(r"(?i)\b(?:sections?|u/s|secs?\.)\s*\d{1,3}[A-Za-z]?", " [SEC] ", t)
    return re.sub(r"[ \t]+", " ", t)


def explicit_refs(text: str):
    return [r for r in extract_sections(text) if r.code in CODES]


def doc_labels(j: Judgment, kb: KB) -> set[str]:
    """Offences the judge explicitly cited (IPC/BNS, canonicalised to IPC ids)."""
    labs = set()
    for r in explicit_refs(j.text):
        if r.code in ("IPC", "BNS"):
            for c in kb.canonical(f"{r.code}_{normalize_section(r.section)}"):
                if c not in AUX:
                    labs.add(c)
    return labs


# --------------------------------------------------------------------------- phi3 (Ollama)
class Phi3:
    """phi3:mini through Ollama, temperature 0, with an on-disk cache so reruns are free and identical."""

    def __init__(self, model: str = "phi3:mini", url: str = "http://localhost:11434", cache: Path | None = None):
        self.model, self.url = model, url
        self.cache_path = cache or (OUT / "phi3_cache.jsonl")
        self.cache: dict[str, str] = {}
        if self.cache_path.exists():
            for line in open(self.cache_path, encoding="utf-8"):
                try:
                    r = json.loads(line)
                    self.cache[r["k"]] = r["v"]
                except Exception:
                    pass
        self.calls = 0
        self.seconds = 0.0

    def complete(self, prompt: str, system: str = "", json_mode: bool = False, max_tokens: int = 256) -> str:
        k = hashlib.md5(f"{self.model}|{system}|{json_mode}|{max_tokens}|{prompt}".encode()).hexdigest()
        if k in self.cache:
            return self.cache[k]
        payload = {"model": self.model, "prompt": prompt, "system": system, "stream": False,
                   "options": {"temperature": 0.0, "num_predict": max_tokens, "num_ctx": 2048, "seed": 7}}
        if json_mode:
            payload["format"] = "json"
        t0 = time.time()
        out = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(f"{self.url}/api/generate", json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    out = json.loads(r.read()).get("response", "")
                break
            except Exception:
                time.sleep(3 * (attempt + 1))
        if out is None:  # counted as a failed (empty) answer, not cached
            self.failures = getattr(self, "failures", 0) + 1
            return ""
        self.calls += 1
        self.seconds += time.time() - t0
        self.cache[k] = out
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"k": k, "v": out}) + "\n")
        return out

    def json(self, prompt: str, system: str = "", max_tokens: int = 256) -> dict:
        raw = self.complete(prompt, system, json_mode=True, max_tokens=max_tokens)
        try:
            return json.loads(raw)
        except Exception:
            m = re.search(r"\{.*\}", raw, re.S)
            try:
                return json.loads(m.group(0)) if m else {}
            except Exception:
                return {}


def parse_code(s) -> str | None:
    s = str(s or "").upper().replace(".", "").replace(" ", "")
    for c in ["BNSS", "BNS", "BSA", "CRPC", "IPC", "IEA"]:
        if c in s:
            return {"CRPC": "CrPC"}.get(c, c)
    if "NYAYA" in s:
        return "BNS"
    if "PENAL" in s:
        return "IPC"
    return None


@dataclass
class Timer:
    t0: float = 0.0

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t0


def dump(obj, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


__all__ = ["KB", "split_of", "load_judgments", "era", "strip_codes", "mask_sections", "explicit_refs",
           "doc_labels", "Phi3", "parse_code", "dump", "find_code_mentions", "Counter", "CODES", "FAMILY",
           "TRANSITION", "OUT", "Timer"]
