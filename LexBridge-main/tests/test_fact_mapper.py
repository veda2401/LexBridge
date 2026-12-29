from datetime import date
import pytest

from lexbridge.generate.pipeline import LexBridge


def test_fact_pattern_murder_post_transition(res):
    lb = LexBridge(res)
    q = "The accused intentionally caused the death of the victim by firing a weapon on 15 August 2024. What offence has been committed and what is the punishment?"
    resolved = lb.resolve_query(q, date(2024, 8, 15))
    assert "BNS_103" in resolved or "IPC_302" in resolved
    # Must NOT mistakenly resolve to negligent death (IPC 304A / BNS 106)
    assert "IPC_304A" not in resolved

    out = lb.answer(q, "2024-08-15")
    assert out["governing_code"]["sections"] == ["BNS_103"]
    assert "Could not identify a specific section" not in out["answer"]
    assert "BNS §103" in out["answer"]
    assert "Dual citation" in out["answer"]


def test_fact_pattern_murder_pre_transition(res):
    lb = LexBridge(res)
    q = "The accused intentionally caused the death of the victim by firing a weapon on 12 March 2019."
    resolved = lb.resolve_query(q, date(2019, 3, 12))
    assert "IPC_302" in resolved or "BNS_103" in resolved

    out = lb.answer(q, "2019-03-12")
    assert out["governing_code"]["sections"] == ["IPC_302"]
    assert "IPC §302" in out["answer"]


def test_fact_pattern_cheating(res):
    lb = LexBridge(res)
    q = "A person fraudulently and dishonestly induced another to deliver valuable property on 10 May 2024."
    resolved = lb.resolve_query(q, date(2024, 5, 10))
    assert "IPC_420" in resolved or "BNS_318" in resolved

    out = lb.answer(q, "2024-05-10")
    assert "IPC_420" in out["governing_code"]["sections"]


def test_fact_pattern_death_by_negligence(res):
    lb = LexBridge(res)
    q = "A driver drove a motor vehicle rashly and negligently on a public highway causing fatal injuries to a pedestrian on 15 August 2024."
    resolved = lb.resolve_query(q, date(2024, 8, 15))
    assert "BNS_106" in resolved or "IPC_304A" in resolved
    assert "BNS_103" not in resolved  # Must NOT resolve to murder


def test_fact_pattern_theft_dwelling(res):
    lb = LexBridge(res)
    q = "The accused broke open a dwelling house at night and dishonestly carried away gold ornaments."
    resolved = lb.resolve_query(q, None)
    assert "BNS_303" in resolved or "IPC_379" in resolved
