"""Automated-review records for E3 (kept apart from human labels).

An automated review is **never** a human verification:

* statuses are ``auto_verified | provisional | flagged | insufficient_evidence``
  (``human_verified`` exists only to *describe* a label a person signed, and an
  automated record may not carry it);
* records have no ``labeller`` and no human verification time;
* records live under ``eval/auto_review/``, never inside ``eval/hand_labels/``,
  so ``hand_labels.load_labels`` and ``release_gate.py`` cannot count them.

``agreementScore`` fields are heuristic agreement measures, not calibrated
probabilities, and are named so.
"""

from __future__ import annotations

from pathlib import Path

SCHEMA = "noor-e3-auto-review/1"

HUMAN_VERIFIED = "human_verified"
AUTO_VERIFIED = "auto_verified"
PROVISIONAL = "provisional"
FLAGGED = "flagged"
INSUFFICIENT = "insufficient_evidence"

AUTO_STATUSES = (AUTO_VERIFIED, PROVISIONAL, FLAGGED, INSUFFICIENT)
ALL_STATUSES = (HUMAN_VERIFIED, *AUTO_STATUSES)

EVENT_TYPES = (
    "word_start", "word_end", "pause", "missed_pause", "madd", "repeat",
    "extra_speech", "ghunnah", "qalqala",
)

# Keys an automated record must never contain (human-verification identity).
FORBIDDEN_KEYS = ("labeller", "verifiedBy", "verifiedAt", "humanVerifiedAt", "reviewer")

AUTO_REVIEW_DIR = Path(__file__).resolve().parent / "auto_review"


class ProvenanceError(ValueError):
    """An automated record claims (or could be mistaken for) human work."""


def check_event(ev: dict) -> None:
    if ev.get("status") not in AUTO_STATUSES:
        raise ProvenanceError(f"automated event has status {ev.get('status')!r}")
    if ev.get("eventType") not in EVENT_TYPES:
        raise ProvenanceError(f"unknown eventType {ev.get('eventType')!r}")
    for k in FORBIDDEN_KEYS:
        if k in ev:
            raise ProvenanceError(f"automated event carries {k!r}")


def check_record(rec: dict) -> None:
    """Raise ProvenanceError unless ``rec`` is a well-formed automated record."""
    if rec.get("schema") != SCHEMA:
        raise ProvenanceError(f"schema {rec.get('schema')!r}")
    if rec.get("reviewKind") != "automated":
        raise ProvenanceError("reviewKind must be 'automated'")
    if rec.get("countsTowardHumanGate") is not False:
        raise ProvenanceError("countsTowardHumanGate must be false")
    if rec.get("status") not in AUTO_STATUSES:
        raise ProvenanceError(f"record status {rec.get('status')!r}")
    for k in FORBIDDEN_KEYS:
        if k in rec:
            raise ProvenanceError(f"automated record carries {k!r}")
    for ev in rec.get("events") or []:
        check_event(ev)


def roll_up(statuses: list[str]) -> str:
    """Label-level status: flagged if any event is flagged; auto_verified only
    when every event is; insufficient when nothing could be checked."""
    if not statuses:
        return INSUFFICIENT
    if FLAGGED in statuses:
        return FLAGGED
    if all(s == AUTO_VERIFIED for s in statuses):
        return AUTO_VERIFIED
    if all(s == INSUFFICIENT for s in statuses):
        return INSUFFICIENT
    return PROVISIONAL
