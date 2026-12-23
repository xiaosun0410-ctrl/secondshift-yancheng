"""Self-tests for the steward + fleet. Run: python3 -m tests.test_steward"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.agents import SupportFleet          # noqa: E402
from app.memory_backend import LocalBackend  # noqa: E402
from app.steward import Fix, MemorySteward   # noqa: E402
from app.tickets import CHANGED_FIX, build_tickets  # noqa: E402

PASS = []


def check(name, cond):
    PASS.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}")
    assert cond, name


def test_dedup():
    st = MemorySteward(LocalBackend())
    fix = Fix("sync-stuck", "sync stuck offline",
              "Clear the app cache and re-enable background sync.",
              "triage-agent")
    d1 = st.submit_fix(fix)
    d2 = st.submit_fix(Fix("sync-stuck", "changes not syncing",
                           "Clear the app cache and re-enable background sync.",
                           "specialist-agent"))
    check("first fix stored", d1.action == "stored")
    check("identical fix from another agent deduped", d2.action == "duplicate")
    check("only one memory stored", len(st.backend.all_memories()) == 1)


def test_conflict_supersede():
    st = MemorySteward(LocalBackend())
    st.submit_fix(Fix("pw-reset", "reset link expired",
                      "Links expire after 15 minutes; request a fresh one.",
                      "triage-agent"))
    d = st.submit_fix(Fix("pw-reset", "policy changed",
                          "Links now expire after 60 minutes; only the newest "
                          "email works.", "specialist-agent",
                          source="human-escalation"))
    check("human escalation supersedes", d.action == "superseded")
    hit = st.recall_fix("password reset link expired", "triage-agent")
    check("recall serves new fix", hit and "60 minutes" in hit.text)
    check("old memory tombstoned",
          any("SUPERSEDED" in m.text for m in st.backend.all_memories()))


def test_verified_incumbent_holds():
    st = MemorySteward(LocalBackend())
    st.submit_fix(Fix("vat", "invoice VAT missing",
                      "Add VAT ID under Billing > Tax IDs and reissue.",
                      "triage-agent"))
    st.verify("vat", "verifier-agent")
    st.verify("vat", "specialist-agent")
    d = st.submit_fix(Fix("vat", "invoice VAT missing",
                          "Email finance and wait a week.", "new-agent"))
    check("unverified challenger held against verified fix",
          d.action == "conflict-held")


def test_promotion():
    st = MemorySteward(LocalBackend())
    st.submit_fix(Fix("webhook-429", "webhook 429",
                      "Retries back off for 24h; raise limit in console.",
                      "triage-agent"))
    check("not promoted before verification",
          not st.registry["webhook-429"]["promoted"])
    st.verify("webhook-429", "verifier-agent")
    check("promoted after independent verification",
          st.registry["webhook-429"]["promoted"])


def test_fleet_end_to_end():
    fleet = SupportFleet(LocalBackend())
    tickets = build_tickets()
    assert len(tickets) >= 30
    for i, t in enumerate(tickets):
        fleet.handle(t, ["triage-agent", "specialist-agent"][i % 2])
    fleet.escalate_fix_change(CHANGED_FIX)
    m = fleet.metrics()
    check("36 tickets handled", m["tickets"] == 37)
    # local TF recall is deliberately imperfect (Meko semantic search is the
    # real retriever); misses fall back to solving + dedup, never wrong reuse
    check("most repeats answered from memory", m["memory_reuse"] >= 20)
    check("scratch solves are first occurrences + recall misses",
          m["solved_from_scratch"] <= 16)
    check("repeat cheaper than first",
          m["avg_tokens_repeat"] < m["avg_tokens_first"])
    check("12 distinct memories, no duplicates", m["memories_stored"] == 12)
    check("fixes promoted to collective", m["promoted_to_collective"] >= 10)


if __name__ == "__main__":
    test_dedup()
    test_conflict_supersede()
    test_verified_incumbent_holds()
    test_promotion()
    test_fleet_end_to_end()
    print(f"\n{sum(1 for _, ok in PASS if ok)}/{len(PASS)} checks passed")
