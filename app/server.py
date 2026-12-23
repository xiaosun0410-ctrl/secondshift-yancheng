"""Minimal web demo (stdlib only): python3 -m app.server [port]

Renders one full SecondShift run: ticket queue, reuse vs solve, steward
decisions, and first-vs-repeat metrics. This is the page that becomes the
submission's demo link once deployed.
"""
from __future__ import annotations

import html
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

from .demo import run_demo


def render() -> str:
    fleet = run_demo(verbose=False)
    m = fleet.metrics()
    rows = "".join(
        f"<tr><td>{r.ticket_id}</td><td>{html.escape(r.agent_id)}</td>"
        f"<td>{r.path}</td><td>{r.steps}</td><td>{r.tokens}</td>"
        f"<td>{html.escape(r.answer)}</td></tr>"
        for r in fleet.results)
    log = "".join(f"<li>{html.escape(line)}</li>" for line in fleet.steward.log)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>SecondShift - never solve it twice</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem auto;max-width:960px;
padding:0 1rem;color:#1a1a2e}}table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #ddd;padding:.4rem .6rem;text-align:left;
font-size:.9rem}}.cards{{display:flex;gap:1rem;flex-wrap:wrap}}
.card{{background:#f4f4fb;border-radius:12px;padding:1rem 1.4rem}}
.card b{{font-size:1.6rem;display:block}}</style></head><body>
<h1>SecondShift</h1>
<p>Multi-agent support with governed shared memory on Meko: search before
solving, deduplicate before writing, supersede stale fixes, promote only
verified ones. Backend for this run: <b>{fleet.backend.name}</b>.</p>
<div class="cards">
<div class="card"><b>{m['memory_reuse']}/{m['tickets']}</b>answered from memory</div>
<div class="card"><b>{m['avg_tokens_first']:.0f} → {m['avg_tokens_repeat']:.0f}</b>
avg tokens first vs repeat ({m['token_reduction_x']}x fewer)</div>
<div class="card"><b>{m['memories_stored']}</b>distinct fixes remembered</div>
<div class="card"><b>{m['promoted_to_collective']}</b>promoted to collective memory</div>
</div>
<h2>Ticket queue</h2>
<table><tr><th>Ticket</th><th>Agent</th><th>Path</th><th>Steps</th>
<th>Tokens</th><th>Answer</th></tr>{rows}</table>
<h2>Memory steward decisions</h2><ul>{log}</ul>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        body = render().encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep stdout clean
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    print(f"SecondShift demo at http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
