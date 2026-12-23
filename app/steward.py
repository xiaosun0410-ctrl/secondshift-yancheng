"""The memory steward: governance layer between agents and shared memory.

Why this exists (the gap we build on): Meko's ``memory_add`` stores text as
written with no duplicate check, and a stale fix stays retrievable next to its
correction. In a support fleet that means three failure modes:

1. The same fix gets stored N times by N agents (noise, wasted quota).
2. An outdated fix outranks the current one (wrong answer, confidently).
3. An unverified guess becomes "collective knowledge" (poisoned memory).

The steward fixes all three before anything reaches shared memory:

* search-before-write dedup (similarity over the fix text),
* conflict detection on structured fields (same issue_key, different fix),
  resolved as an explicit supersede chain with provenance - the old memory is
  rewritten to a tombstone pointing at its replacement, never silently kept,
* a verification lifecycle: candidate -> verified (second agent or human
  confirms) -> promoted to collective memory via ``memory_promote``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .memory_backend import MemoryHit, cosine, tokenize

DEDUP_THRESHOLD = 0.82     # near-identical fix text -> duplicate
RELATED_THRESHOLD = 0.15   # recall floor for the local TF backend;
                           # Meko's semantic scores run higher - retune live


@dataclass
class Fix:
    issue_key: str          # stable slug, e.g. "password-reset-link-expired"
    symptom: str            # how the customer describes it
    resolution: str         # the fix that worked
    agent_id: str
    source: str = "agent"   # agent | human-escalation
    verified_by: list[str] = field(default_factory=list)

    def memory_text(self) -> str:
        return (f"[{self.issue_key}] Symptom: {self.symptom} "
                f"Fix: {self.resolution}")


@dataclass
class StewardDecision:
    action: str             # stored | duplicate | superseded | conflict-held
    memory_id: str = ""
    detail: str = ""
    related: list[MemoryHit] = field(default_factory=list)


class MemorySteward:
    def __init__(self, backend) -> None:
        self.backend = backend
        # issue_key -> {memory_id, resolution, status, verified_by, history}
        self.registry: dict[str, dict] = {}
        self.log: list[str] = []

    # ------------------------------------------------------------------
    def _similar(self, text: str, agent_id: str) -> list[MemoryHit]:
        return self.backend.context_search(text, agent_id, limit=8)

    def submit_fix(self, fix: Fix) -> StewardDecision:
        """Route a newly resolved fix into shared memory, governed."""
        hits = self._similar(fix.memory_text(), fix.agent_id)
        known = self.registry.get(fix.issue_key)

        # 1) exact/near duplicate of an active fix -> don't store again;
        #    count it as an independent confirmation instead.
        for hit in hits:
            if hit.metadata.get("issue_key") == fix.issue_key and \
                    hit.metadata.get("status") == "active":
                sim = cosine(Counter(tokenize(fix.resolution)),
                             Counter(tokenize(hit.metadata.get("resolution", ""))))
                if sim >= DEDUP_THRESHOLD:
                    entry = self.registry[fix.issue_key]
                    if fix.agent_id not in entry["verified_by"]:
                        entry["verified_by"].append(fix.agent_id)
                    self._maybe_promote(fix.issue_key)
                    msg = (f"duplicate of {hit.memory_id} (sim={sim:.2f}); "
                           f"counted as confirmation by {fix.agent_id}")
                    self.log.append(msg)
                    return StewardDecision("duplicate", hit.memory_id, msg, hits)

        # 2) same issue, materially different fix -> conflict. A human
        #    escalation or an already-verified fix wins; otherwise hold for
        #    verification instead of overwriting collective memory.
        if known and known["status"] == "active":
            incumbent_verified = len(known["verified_by"]) >= 2
            challenger_wins = fix.source == "human-escalation" or \
                not incumbent_verified
            if not challenger_wins:
                msg = (f"conflict held: {fix.issue_key} already has a verified "
                       f"fix; challenger from {fix.agent_id} needs verification")
                self.log.append(msg)
                return StewardDecision("conflict-held", known["memory_id"],
                                       msg, hits)
            return self._supersede(fix, known, hits)

        # 3) genuinely new fix -> store as candidate.
        return self._store(fix, hits, supersedes=None)

    # ------------------------------------------------------------------
    def _store(self, fix: Fix, hits: list[MemoryHit],
               supersedes: str | None) -> StewardDecision:
        meta = {"issue_key": fix.issue_key, "resolution": fix.resolution,
                "status": "active", "source": fix.source,
                "supersedes": supersedes or ""}
        mid = self.backend.memory_add(fix.memory_text(), fix.agent_id, meta)
        self.registry[fix.issue_key] = {
            "memory_id": mid, "resolution": fix.resolution,
            "status": "active", "writer": fix.agent_id,
            "verified_by": [fix.agent_id] if fix.source == "human-escalation"
                           else [],
            "history": [supersedes] if supersedes else [],
            "promoted": False}
        action = "superseded" if supersedes else "stored"
        msg = f"{action}: {fix.issue_key} -> memory {mid} by {fix.agent_id}"
        self.log.append(msg)
        self._maybe_promote(fix.issue_key)
        return StewardDecision(action, mid, msg, hits)

    def _supersede(self, fix: Fix, known: dict,
                   hits: list[MemoryHit]) -> StewardDecision:
        old_id, old_writer = known["memory_id"], known["writer"]
        decision = self._store(fix, hits, supersedes=old_id)
        # Tombstone the old memory so retrieval can never serve it as current.
        # memory_update requires the original writer's agent_id (Meko rule).
        try:
            self.backend.memory_update(
                old_id,
                f"[{fix.issue_key}] SUPERSEDED by memory {decision.memory_id}. "
                f"Old fix no longer valid: {known['resolution']}",
                old_writer)
        except Exception as exc:  # keep the chain honest even if update fails
            self.log.append(f"tombstone failed for {old_id}: {exc}")
        self.log.append(
            f"supersede chain: {old_id} -> {decision.memory_id} "
            f"({fix.source} fix replaced the previous one)")
        return decision

    def verify(self, issue_key: str, verifier_agent_id: str) -> bool:
        """A second agent (or human) confirms the active fix works."""
        entry = self.registry.get(issue_key)
        if not entry or entry["status"] != "active":
            return False
        if verifier_agent_id not in entry["verified_by"] and \
                verifier_agent_id != entry["writer"]:
            entry["verified_by"].append(verifier_agent_id)
        return self._maybe_promote(issue_key)

    def _maybe_promote(self, issue_key: str) -> bool:
        entry = self.registry[issue_key]
        if entry["promoted"] or len(entry["verified_by"]) < 1:
            return False
        # verified at least once beyond the writer -> collective memory
        if entry["writer"] in entry["verified_by"] and \
                len(entry["verified_by"]) < 2:
            return False
        self.backend.memory_promote([entry["memory_id"]], entry["writer"])
        entry["promoted"] = True
        self.log.append(f"promoted to collective memory: {issue_key} "
                        f"({entry['memory_id']})")
        return True

    # ------------------------------------------------------------------
    def recall_fix(self, symptom: str, agent_id: str) -> MemoryHit | None:
        """Search-before-solving: best active, non-superseded fix, if any.

        Accepts the top hit only when it clears the floor AND beats the best
        hit for a different issue by a margin - a near-tie means "not sure",
        and solving from scratch beats serving the wrong fix confidently.
        """
        candidates = [h for h in self.backend.context_search(
            symptom, agent_id, limit=8)
            if h.metadata.get("status") == "active"
            and "SUPERSEDED" not in h.text]
        if not candidates or candidates[0].score < RELATED_THRESHOLD:
            return None
        top = candidates[0]
        rivals = [h for h in candidates[1:]
                  if h.metadata.get("issue_key") != top.metadata.get("issue_key")]
        if rivals and top.score < rivals[0].score * 1.4:
            return None
        return top
