"""Synthetic support tickets: 36 tickets, 12 issue types, deliberate repeats.

Each issue type appears 3 times with different customer wording. The first
occurrence must be solved from scratch; repeats should be answered from
shared memory. One issue (password reset) changes its correct fix mid-stream
via a human escalation, to exercise conflict/supersede handling.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Ticket:
    ticket_id: str
    customer_text: str
    issue_key: str
    # ground-truth fix for this ticket (what a full investigation finds)
    true_fix: str
    fix_source: str = "agent"  # agent | human-escalation


ISSUES = [
    ("password-reset-link-expired",
     "Password reset links expire after 15 minutes; ask the customer to request "
     "a fresh link and click it immediately, checking spam folder first.",
     ["I clicked the password reset link in my email and it says expired, "
      "now I cannot log in",
      "reset link expired again, second email also says link no longer valid",
      "the link to reset my password keeps saying expired before I can use it"]),
    ("invoice-vat-missing",
     "Invoices for EU business customers need a VAT ID on the billing profile; "
     "add it under Settings > Billing > Tax IDs and reissue the invoice.",
     ["our invoice does not show VAT, accounting rejected it",
      "VAT number missing on the PDF invoice we downloaded",
      "invoice has no tax ID printed, finance needs it corrected"]),
    ("sync-stuck-offline",
     "Stuck offline sync is caused by a corrupted local queue; clear the app "
     "cache and re-enable background sync, changes upload within a minute.",
     ["app says offline and my changes are not syncing to the team",
      "sync stuck for two days, edits never reach my colleagues",
      "everything shows pending sync, nothing uploads"]),
    ("sso-saml-clock-skew",
     "SAML login failures with 'assertion expired' mean the IdP clock is "
     "skewed; sync the identity provider server time via NTP and retry.",
     ["SSO login fails with assertion expired for everyone in our company",
      "SAML single sign on broken since this morning, expired assertion error",
      "employees cannot log in through Okta, assertion not yet valid message"]),
    ("export-csv-encoding",
     "CSV exports garble non-English characters when opened in Excel; export "
     "with UTF-8 BOM enabled in Settings > Export, or import via Data > From Text.",
     ["exported CSV shows garbled characters for Chinese customer names",
      "Excel mangles accented letters in the export file",
      "csv download encoding broken, names turn into question marks"]),
    ("webhook-429-retry",
     "Webhook 429 responses mean the endpoint rate limit was hit; deliveries "
     "retry with exponential backoff for 24 hours, raise the limit in the "
     "developer console if sustained.",
     ["our webhook endpoint keeps getting 429 and events are missing",
      "webhooks failing with too many requests, are events lost",
      "delivery log shows 429 errors for the order webhook"]),
    ("mobile-push-delayed",
     "Delayed push notifications on Android are caused by battery optimisation "
     "killing the app; whitelist the app in battery settings and re-enable "
     "notifications.",
     ["push notifications arrive hours late on my Android phone",
      "mobile alerts only show up when I open the app",
      "notifications delayed on Samsung device, messages come in batches"]),
    ("api-key-scope-denied",
     "API 403 'insufficient scope' means the key was created read-only; create "
     "a new key with write scope in Settings > API Keys, old keys cannot be "
     "upgraded.",
     ["API returns 403 insufficient scope when creating records",
      "our integration can read but every write is forbidden",
      "api key denied for POST requests, GET works fine"]),
    ("duplicate-billing-charge",
     "Duplicate charges after a plan change are a proration artefact; the "
     "second charge auto-refunds within 5 business days, no action needed.",
     ["I was charged twice this month after upgrading my plan",
      "double billing on my card, two identical charges",
      "why are there two payments taken for one subscription"]),
    ("search-results-stale",
     "Stale search results mean the index lagged after a bulk import; trigger "
     "a reindex from Settings > Search, results refresh within 10 minutes.",
     ["search does not find products we imported yesterday",
      "new items missing from search results, old deleted ones still show",
      "site search is out of date after our catalogue import"]),
    ("two-factor-lost-phone",
     "Lost authenticator phone: an admin can reset 2FA from Members > Security "
     "after verifying identity with a recovery code or support call.",
     ["I lost my phone with the authenticator app and cannot pass 2FA",
      "new phone, two factor codes gone, locked out of my account",
      "authenticator app deleted, how do I get back into my account"]),
    ("report-timezone-wrong",
     "Reports use the workspace timezone, not the viewer's; set it under "
     "Settings > Workspace > Timezone and regenerate the report.",
     ["daily report numbers are shifted, looks like wrong timezone",
      "report dates are off by one day for our Tokyo office",
      "analytics timestamps do not match our local time"]),
]

# Mid-stream policy change: the password-reset fix changes. A human specialist
# escalates the new procedure; the old memory must be superseded, not coexist.
CHANGED_FIX = Ticket(
    ticket_id="T-ESC-1",
    customer_text="(internal escalation) Password reset policy changed",
    issue_key="password-reset-link-expired",
    true_fix="Password reset links now expire after 60 minutes and old links "
             "are revoked when a new one is requested; ask the customer to "
             "use only the most recent email and ignore earlier links.",
    fix_source="human-escalation")


def build_tickets() -> list[Ticket]:
    """Interleave first occurrences and repeats like a real queue."""
    tickets: list[Ticket] = []
    rounds = list(zip(*[texts for _, _, texts in ISSUES]))
    n = 0
    for round_no, texts in enumerate(rounds):
        for (issue_key, fix, _), text in zip(ISSUES, texts):
            n += 1
            tickets.append(Ticket(f"T-{n:02d}", text, issue_key, fix))
    return tickets
