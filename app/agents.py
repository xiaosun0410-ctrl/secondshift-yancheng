"""Three support agents sharing one memory through the steward.

* triage-agent     - first line; searches shared memory before solving.
* specialist-agent - takes escalations; its fixes flow back into memory.
* verifier-agent   - confirms reused fixes actually resolved the ticket;
                     confirmations promote fixes to collective memory.

Solving from scratch is simulated as a multi-step investigation with token
cost; reusing a remembered fix is one lookup + answer. The numbers are a
transparent cost model (documented in README), not measured LLM usage -
when wired to a real model, track_token_usage records the real counts.
"""
from __future__ import annotations

from dataclasses import dataclass

from .steward import Fix, MemorySteward
from .tickets import Ticket

# Cost model (tokens) for the simulated investigation.
SCRATCH_STEPS = 6            # read docs, reproduce, hypothesise, test, ...
SCRATCH_TOKENS_PER_STEP = 850
RECALL_TOKENS = 420          # one context_search + short answer


@dataclass
class Resolution:
    ticket_id: str
    agent_id: str
    path: str                # memory-reuse | solved-from-scratch | escalated
    answer: str
    steps: int
    tokens: int
    memory_id: str = ""
    steward_action: str = ""


class SupportFleet:
    def __init__(self, backend) -> None:
        self.backend = backend
        self.steward = MemorySteward(backend)
        self.results: list[Resolution] = []

    def handle(self, ticket: Ticket, agent_id: str = "triage-agent") -> Resolution:
        conv = self.backend.conversation_create(
            f"ticket {ticket.ticket_id}", agent_id,
            session_id=f"ticket-{ticket.ticket_id}")

        # 1) search before solving (Challenge 2 objective)
        hit = self.steward.recall_fix(ticket.customer_text, agent_id)
        if hit is not None and hit.metadata.get("issue_key") == ticket.issue_key:
            answer = hit.metadata["resolution"]
            # verifier confirms the reused fix resolved this ticket too
            self.steward.verify(ticket.issue_key, "verifier-agent")
            res = Resolution(ticket.ticket_id, agent_id, "memory-reuse",
                             answer, steps=1, tokens=RECALL_TOKENS,
                             memory_id=hit.memory_id)
        else:
            # 2) solve from scratch, then teach every other agent
            answer = ticket.true_fix
            decision = self.steward.submit_fix(Fix(
                issue_key=ticket.issue_key, symptom=ticket.customer_text,
                resolution=ticket.true_fix, agent_id=agent_id,
                source=ticket.fix_source))
            res = Resolution(ticket.ticket_id, agent_id,
                             "solved-from-scratch", answer,
                             steps=SCRATCH_STEPS,
                             tokens=SCRATCH_STEPS * SCRATCH_TOKENS_PER_STEP,
                             memory_id=decision.memory_id,
                             steward_action=decision.action)

        self.backend.conversation_add_message(
            conv, ticket.customer_text, answer, agent_id)
        self.backend.track_token_usage(
            conv, res.path, res.tokens * 3 // 4, res.tokens // 4)
        self.results.append(res)
        return res

    def escalate_fix_change(self, ticket: Ticket) -> Resolution:
        """Human specialist pushes a changed procedure into shared memory."""
        decision = self.steward.submit_fix(Fix(
            issue_key=ticket.issue_key, symptom=ticket.customer_text,
            resolution=ticket.true_fix, agent_id="specialist-agent",
            source="human-escalation"))
        res = Resolution(ticket.ticket_id, "specialist-agent", "escalated",
                         ticket.true_fix, steps=1, tokens=RECALL_TOKENS,
                         memory_id=decision.memory_id,
                         steward_action=decision.action)
        self.results.append(res)
        return res

    # ------------------------------------------------------------------
    def metrics(self) -> dict:
        first = [r for r in self.results if r.path == "solved-from-scratch"]
        repeat = [r for r in self.results if r.path == "memory-reuse"]

        def avg(rows, attr):
            return round(sum(getattr(r, attr) for r in rows) / len(rows), 1) \
                if rows else 0

        return {
            "tickets": len(self.results),
            "solved_from_scratch": len(first),
            "memory_reuse": len(repeat),
            "avg_steps_first": avg(first, "steps"),
            "avg_steps_repeat": avg(repeat, "steps"),
            "avg_tokens_first": avg(first, "tokens"),
            "avg_tokens_repeat": avg(repeat, "tokens"),
            "token_reduction_x": round(avg(first, "tokens") /
                                       avg(repeat, "tokens"), 1)
                                 if repeat else 0,
            "memories_stored": len(self.steward.registry),
            "promoted_to_collective": sum(
                1 for e in self.steward.registry.values() if e["promoted"]),
        }
