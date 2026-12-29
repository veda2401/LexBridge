"""Statute Title Retriever for Fact-Pattern Legal Queries.

Performs lexical retrieval (BM25) over statutory section titles and descriptions
to provide candidate sections to the LLM without hardcoded keyword tables.
"""
from __future__ import annotations

import re
from typing import Any

from rank_bm25 import BM25Okapi

STOP_WORDS = set(
    "the a an of and or to in for by with is was be on as at that this it its from "
    "are were has have had which shall any not under who whoever commits punished "
    "with description either imprisonment term extend fine both punishment offence "
    "committed what accused victim person case section act law provision held alleged".split()
)

# Canonical substantive links between statutory definition and penalty sections
DEFINITION_TO_PENALTY = {
    "IPC_300": "IPC_302",
    "IPC_299": "IPC_304",
    "IPC_378": "IPC_379",
    "IPC_380": "IPC_379",
    "IPC_442": "IPC_379",
    "IPC_383": "IPC_384",
    "IPC_390": "IPC_392",
    "IPC_415": "IPC_420",
    "IPC_463": "IPC_465",
    "IPC_499": "IPC_500",
    "IPC_503": "IPC_506",
    "BNS_100": "BNS_105",
    "BNS_101": "BNS_103",
    "BNS_305": "BNS_303",
}
PENALTY_TO_DEFINITION = {v: k for k, v in DEFINITION_TO_PENALTY.items()}


def tokenize_legal_text(text: str) -> list[str]:
    """Tokenize text into lowercase legal tokens, stripping common stopwords."""
    tokens = re.findall(r"[a-z]+|\d+[a-z]?", (text or "").lower())
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


class StatuteTitleRetriever:
    """Retrieves top candidate legal provisions by matching factual queries against statute titles."""

    def __init__(self, store: dict[str, Any]):
        self.section_ids: list[str] = []
        self.titles: list[str] = []
        self.corpus_tokens: list[list[str]] = []

        for sid, st in store.items():
            code = sid.split("_")[0]
            if code in ("IPC", "BNS", "CrPC", "BNSS", "BSA"):
                title = str(getattr(st, "title", "") or "")
                text = str(getattr(st, "text", "") or "")[:400]
                # Combine section ID, title (weighted 3x), and opening statutory definition
                combined = f"{sid} {title} {title} {title} {text}"
                toks = tokenize_legal_text(combined)
                if toks:
                    self.section_ids.append(sid)
                    self.titles.append(title)
                    self.corpus_tokens.append(toks)

        if not self.corpus_tokens:
            self.corpus_tokens = [["empty"]]
            self.section_ids = ["NONE"]
            self.titles = ["None"]

        self.bm25 = BM25Okapi(self.corpus_tokens)

    def retrieve(self, query: str, top_k: int = 15) -> list[tuple[str, str, float]]:
        """Retrieve top_k (section_id, title, score) candidates for a natural fact query."""
        q_toks = tokenize_legal_text(query)
        if not q_toks:
            return []
        scores = self.bm25.get_scores(q_toks)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        results = [
            (self.section_ids[i], self.titles[i], float(scores[i]))
            for i in order
            if scores[i] > 0
        ]

        # Expand companion definition/penalty sections if not already in results
        seen = {sid for sid, _, _ in results}
        expanded = list(results)
        for sid, title, score in results:
            companion = DEFINITION_TO_PENALTY.get(sid) or PENALTY_TO_DEFINITION.get(sid)
            if companion and companion not in seen:
                seen.add(companion)
                expanded.append((companion, f"Connected provision to {sid}", score * 0.95))

        return expanded[: top_k + 5]
