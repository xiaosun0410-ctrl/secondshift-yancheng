"""SecondShift demo: never solve the same support issue twice.

Run:  python3 -m app.demo          (local backend, no account needed)
      MEKO_API_KEY=... MEKO_DATAPACK_ID=... python3 -m app.demo
"""
from __future__ import annotations

from .agents import SupportFleet
from .memory_backend import make_backend
from .tickets import CHANGED_FIX, build_tickets

AGENTS = ["triage-agent", "specialist-agent"]  # alternate shifts


def run_demo(verbose: bool = True) -> SupportFleet:
    backend = make_backend()
    fleet = SupportFleet(backend)
    tickets = build_tickets()

    if verbose:
        print(f"SecondShift demo - backend: {backend.name}")
        print(f"{len(tickets)} synthetic tickets, 12 issue types, "
              f"agents alternate shifts\n")

    for i, ticket in enumerate(tickets):
        agent = AGENTS[i % len(AGENTS)]
        res = fleet.handle(ticket, agent)
        if verbose:
            mark = "REUSE " if res.path == "memory-reuse" else "SOLVE "
            print(f"{mark} {ticket.ticket_id} [{agent}] "
                  f"{ticket.issue_key:<32} steps={res.steps} "
                  f"tokens={res.tokens}"
                  + (f" steward={res.steward_action}" if res.steward_action
                     else f" memory={res.memory_id}"))
        # after the queue, a human specialist changes one procedure
    if verbose:
        print("\n-- human escalation: password-reset policy changed --")
    esc = fleet.escalate_fix_change(CHANGED_FIX)
    if verbose:
        print(f"ESCAL {esc.ticket_id} [specialist-agent] "
              f"steward={esc.steward_action} memory={esc.memory_id}")
        for line in fleet.steward.log:
            if "supersede" in line or "promoted" in line or "duplicate" in line:
                print(f"  steward: {line}")

    # a repeat ticket after the change must get the NEW fix, never the old
    from .tickets import Ticket
    after = fleet.handle(Ticket(
        "T-AFTER", "password reset link expired, cannot log in",
        "password-reset-link-expired", CHANGED_FIX.true_fix), "triage-agent")
    if verbose:
        print(f"\nAfter change: {after.ticket_id} path={after.path}")
        print(f"  answer: {after.answer}")
        assert "60 minutes" in after.answer, "stale fix served!"
        print("  OK: new fix served, superseded fix not resurrected")

    m = fleet.metrics()
    if verbose:
        print("\n== First-time vs repeat (Challenge 2 expected outcome) ==")
        print(f"tickets handled          : {m['tickets']}")
        print(f"solved from scratch      : {m['solved_from_scratch']}")
        print(f"answered from memory     : {m['memory_reuse']}")
        print(f"avg steps  first/repeat  : {m['avg_steps_first']} / "
              f"{m['avg_steps_repeat']}")
        print(f"avg tokens first/repeat  : {m['avg_tokens_first']} / "
              f"{m['avg_tokens_repeat']}  ({m['token_reduction_x']}x fewer)")
        print(f"distinct fixes in memory : {m['memories_stored']} "
              f"(36 tickets -> 12 memories, no duplicates)")
        print(f"promoted to collective   : {m['promoted_to_collective']}")
    return fleet


if __name__ == "__main__":
    run_demo()
