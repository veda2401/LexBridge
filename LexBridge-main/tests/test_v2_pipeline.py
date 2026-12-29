"""v2 pipeline contracts, with a stub resolver and a tiny in-memory knowledge base (no downloads)."""
from datetime import date

from lexbridge.schemas import ChangeType, SectionMapping, StatuteSection
from lexbridge.v2.common import mask_sections, strip_codes
from lexbridge.v2.pipeline import LexBridgeV2, normalise


class _KB:
    def __init__(self):
        self.statutes = [StatuteSection(code="IPC", section="302", title="Punishment for murder"),
                         StatuteSection(code="BNS", section="103", title="Punishment for murder"),
                         StatuteSection(code="BNS", section="302", title="Uttering words to wound religious feelings")]
        self.by_id = {s.id: s for s in self.statutes}
        # pretend the acts are fully known (>100 sections) so existence checks are evidence
        self.sections = {"IPC": {"302"} | {str(i) for i in range(500, 620)},
                         "BNS": {"103", "302"} | {str(i) for i in range(400, 520)}}
        m = SectionMapping(old_code="IPC", old_section="302", new_code="BNS", new_section="103",
                           title="Murder", change_type=ChangeType.punishment_changed)
        self.mappings, self.fwd, self.rev, self.suspect = [m], {m.old_id: m}, {m.new_id: [m]}, set()

    def exists(self, code, sec):
        return sec in self.sections.get(code, set())

    def title(self, sid):
        s = self.by_id.get(sid)
        return s.title if s else ""

    def counterparts(self, sid):
        return [self.fwd[sid].new_id] if sid in self.fwd else [m.old_id for m in self.rev.get(sid, [])]


class _StubResolver:
    def __init__(self, probs):
        self.probs = probs

    def predict_proba(self, exs):
        return [dict(self.probs) for _ in exs]


def test_mapping_comes_from_table_not_model():
    kb = _KB()
    out = LexBridgeV2(kb, _StubResolver({"IPC": 0.9, "BNS": 0.1})).analyze(
        "accused charged u/s 302 for stabbing", offence_date=date(2024, 3, 10))
    s = out["sections"][0]
    assert (s["code"], s["section"]) == ("IPC", "302")
    assert s["mapping"]["rows"][0]["new"] == "BNS_103"
    assert out["governing_law"]["substantive"] == "IPC"


def test_validator_rejects_reading_that_does_not_exist():
    kb = _KB()
    # the model prefers IPC, but IPC has no section 103 → the BNS reading is used
    out = LexBridgeV2(kb, _StubResolver({"IPC": 0.8, "BNS": 0.2})).analyze("u/s 103", offence_date=date(2025, 1, 1))
    assert out["sections"][0]["code"] == "BNS"


def test_low_confidence_is_flagged_ambiguous():
    kb = _KB()
    out = LexBridgeV2(kb, _StubResolver({"IPC": 0.52, "BNS": 0.48})).analyze("Section 302")
    s = out["sections"][0]
    assert s["ambiguous"] and s["alternative"] == "BNS"


def test_explicit_code_is_kept():
    kb = _KB()
    out = LexBridgeV2(kb, _StubResolver({"IPC": 0.99, "BNS": 0.01})).analyze("Section 302 BNS")
    assert out["sections"][0]["code"] == "BNS" and out["sections"][0]["method"] == "explicit"


def test_masking_removes_codes_and_numbers():
    t = "convicted under Section 302 IPC and 34 of the Indian Penal Code; Cr.P.C. applies"
    m = mask_sections(t)
    assert "302" not in m and "IPC" not in m and "Penal" not in m
    assert "IPC" not in strip_codes("u/s 420 I.P.C.")


def test_normalise():
    assert "u/s" in normalise("U / S 302 r / w 34 I. P. C.") and "IPC" in normalise("I. P. C.")
