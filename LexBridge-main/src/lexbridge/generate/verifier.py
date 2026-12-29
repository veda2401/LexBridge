"""Claim verifier: each answer line is a claim; it must be supported by the chunk / statute it cites."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .prompts import VERIFY_PROMPT

CITE = re.compile(r"\[([^\[\]]+?)\]")
STOP = set("the a an of and or to in for by with is was be on as at that this it from are were has have had "
           "which shall any under section sections".split())


def _content(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+|\d+", s.lower()) if w not in STOP and len(w) > 1]


def lexical_support(claim: str, evidence: str) -> float:
    c = _content(CITE.sub("", claim))
    if not c:
        return 1.0
    ev = set(_content(evidence))
    return sum(w in ev for w in c) / len(c)


@dataclass
class ClaimCheck:
    claim: str
    citations: list[str]
    supported: bool
    support: float


def split_claims(answer: str) -> list[str]:
    return [l.strip() for l in answer.splitlines() if l.strip() and CITE.search(l)]


def normalize_citation(cite: str) -> str:
    """Normalize citation strings like 'BNS Section 103' or 'BNS 103' to 'BNS §103'."""
    c = cite.strip()
    c = re.sub(r"\b(section|sec\.?|s\.)\s*", "§", c, flags=re.IGNORECASE)
    c = re.sub(r"§\s+", "§", c)
    c = re.sub(r"^(IPC|BNS|CrPC|BNSS|IEA|BSA)\s+(\d+[A-Z]?(?:\(\d+\))?)", r"\1 §\2", c, flags=re.IGNORECASE)
    return c


def verify(answer: str, evidence: dict[str, str], llm=None, threshold: float = 0.5) -> tuple[list[ClaimCheck], float]:
    checks = []
    # Flexible lookup mapping
    norm_evidence = {normalize_citation(k).lower(): v for k, v in evidence.items()}
    norm_evidence.update({k.lower(): v for k, v in evidence.items()})

    for claim in split_claims(answer):
        raw_cites = [c.strip() for c in CITE.findall(claim)]
        cites = []
        ev_pieces = []
        for rc in raw_cites:
            nc = normalize_citation(rc)
            cites.append(nc)
            text = (evidence.get(rc) or evidence.get(nc) or
                    norm_evidence.get(rc.lower()) or norm_evidence.get(nc.lower()) or "")
            if text:
                ev_pieces.append(text)
        ev = " ".join(ev_pieces)
        s = lexical_support(claim, ev) if ev else 0.0
        ok = s >= threshold
        if llm is not None and ev and getattr(llm, "name", "") != "mock":  # pragma: no cover - real LLM judge
            out = llm.complete_json(VERIFY_PROMPT.format(claim=claim, evidence=ev[:2000]), task="verify",
                                    context={"claim": claim, "evidence": ev})
            ok = bool(out.get("supported", ok))
        checks.append(ClaimCheck(claim, cites, ok, round(s, 3)))
    score = sum(c.supported for c in checks) / len(checks) if checks else 0.0
    return checks, round(score, 3)
