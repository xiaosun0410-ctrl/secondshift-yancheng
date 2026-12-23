"""Memory backends for SecondShift.

Two implementations of the same small interface:

* ``LocalBackend``  - in-process store with TF cosine search. Runs anywhere,
  no account, no network. This is what the demo and tests use by default.
* ``MekoBackend``   - talks to Meko Cloud over its MCP endpoint
  (https://mcp.mekodata.ai/mcp) using JSON-RPC ``tools/call`` with a Bearer
  API key, per the public Meko docs (docs.mekodata.ai/reference/mcp-server).
  Written against the documented tool names/inputs; NOT yet verified against
  a live account (registration pending). Select it with MEKO_API_KEY +
  MEKO_DATAPACK_ID env vars; failures raise instead of silently falling back,
  so a demo never fakes a Meko call.

Interface (mirrors the Meko tools we use):
    context_search(query, agent_id, limit) -> list[MemoryHit]
    memory_add(text, agent_id, metadata)   -> memory_id (str)
    memory_update(memory_id, text, agent_id)
    memory_promote(memory_ids, agent_id)   -> promoted ids
    conversation_create(title, agent_id, session_id) -> conversation_id
    conversation_add_message(conversation_id, input, output, agent_id)
    track_token_usage(conversation_id, name, input_tokens, output_tokens, model)
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass, field

STOPWORDS = {
    "the", "a", "an", "to", "of", "and", "or", "is", "are", "it", "i", "my",
    "me", "we", "you", "when", "after", "before", "with", "for", "on", "in",
    "at", "this", "that", "can", "cant", "cannot", "not", "no", "do", "does",
}


def _stem(token: str) -> str:
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


SYNONYMS = {
    "sso": "saml", "signin": "login", "logon": "login",
    "garbled": "encoding", "mangles": "encoding", "mangled": "encoding",
    "stuck": "offline", "pending": "offline",
    "delayed": "late", "batches": "late",
    "denied": "forbidden", "scope": "forbidden",
    "double": "duplicate", "twice": "duplicate",
    "stale": "outdated", "missing": "absent",
    "locked": "lockout", "authenticator": "2fa",
    "shifted": "timezone", "timestamps": "timezone",
    "expired": "expire", "expiry": "expire",
}


CJK_STOP_BIGRAMS = {
    "的了", "了的", "我们", "你们", "他们", "这个", "那个", "什么", "怎么",
    "为什么", "没有", "不是", "就是", "还是", "已经", "可以", "需要",
    "一下", "一个", "时候", "现在", "之后", "之前", "进行", "通过",
}


def tokenize(text: str) -> list[str]:
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in STOPWORDS or len(t) <= 1:
            continue
        t = SYNONYMS.get(t, t)
        out.append(_stem(t))
    # CJK: character bigrams (no segmenter dependency; works for the
    # Chinese manufacturing tickets in the Yancheng scenario).
    for run in re.findall(r"[一-鿿]+", text):
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in CJK_STOP_BIGRAMS:
                out.append(bg)
    return out


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[t] * b[t] for t in a.keys() & b.keys())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


@dataclass
class MemoryHit:
    memory_id: str
    text: str
    score: float
    agent_id: str = ""
    metadata: dict = field(default_factory=dict)
    bucket: str = "memory"  # memory | knowledge_base | conversation


@dataclass
class _Record:
    memory_id: str
    text: str
    agent_id: str
    metadata: dict
    promoted: bool = False


class LocalBackend:
    """In-process stand-in with the same semantics we rely on from Meko.

    Deliberately mirrors one documented Meko behaviour: ``memory_add`` stores
    text as written with NO duplicate check (docs.mekodata.ai/concepts/memory),
    so deduplication is the caller's job - that is exactly what the steward
    layer in steward.py does.
    """

    name = "local"

    def __init__(self) -> None:
        self._records: list[_Record] = []
        self._conversations: dict[str, list[dict]] = {}
        self.token_usage: list[dict] = []

    # -- memory ---------------------------------------------------------
    def memory_add(self, text: str, agent_id: str,
                   metadata: dict | None = None) -> str:
        rec = _Record(uuid.uuid4().hex[:12], text, agent_id, metadata or {})
        self._records.append(rec)
        return rec.memory_id

    def memory_update(self, memory_id: str, text: str, agent_id: str) -> None:
        for rec in self._records:
            if rec.memory_id == memory_id:
                if rec.agent_id != agent_id:
                    raise PermissionError("memory_update: agent_id must match writer")
                rec.text = text
                return
        raise KeyError(memory_id)

    def memory_promote(self, memory_ids: list[str], agent_id: str) -> list[str]:
        promoted = []
        for rec in self._records:
            if rec.memory_id in memory_ids:
                rec.promoted = True
                promoted.append(rec.memory_id)
        return promoted

    def context_search(self, query: str, agent_id: str,
                       limit: int = 5) -> list[MemoryHit]:
        q = Counter(tokenize(query))
        hits = []
        for rec in self._records:
            # index text + structured fields (issue key weighted), echoing
            # Meko's hybrid semantic/keyword/entity ranking
            issue = str(rec.metadata.get("issue_key", "")).replace("-", " ")
            indexed = f"{rec.text} {issue} {issue}"
            score = cosine(q, Counter(tokenize(indexed)))
            if score > 0.05:
                hits.append(MemoryHit(
                    rec.memory_id, rec.text, round(score, 4), rec.agent_id,
                    dict(rec.metadata),
                    "knowledge_base" if rec.promoted else "memory"))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    def all_memories(self) -> list[MemoryHit]:
        return [MemoryHit(r.memory_id, r.text, 1.0, r.agent_id,
                          dict(r.metadata),
                          "knowledge_base" if r.promoted else "memory")
                for r in self._records]

    # -- conversations / traces ----------------------------------------
    def conversation_create(self, title: str, agent_id: str,
                            session_id: str | None = None) -> str:
        cid = session_id or uuid.uuid4().hex[:12]
        self._conversations.setdefault(cid, [])
        return cid

    def conversation_add_message(self, conversation_id: str, input: str,
                                 output: str, agent_id: str) -> None:
        self._conversations.setdefault(conversation_id, []).append(
            {"input": input, "output": output, "agent_id": agent_id})

    def track_token_usage(self, conversation_id: str, name: str,
                          input_tokens: int, output_tokens: int,
                          model: str = "simulated") -> None:
        self.token_usage.append({
            "conversation_id": conversation_id, "name": name,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens, "model": model})


class MekoBackend:
    """Meko Cloud via MCP streamable HTTP (JSON-RPC tools/call).

    Endpoint and tool inputs follow docs.mekodata.ai/reference/mcp-server:
    POST https://mcp.mekodata.ai/mcp, headers Authorization: Bearer <key>
    (keys start with mko_tkn_) and User-Agent; datapack selected per call via
    ``datapack_id``. Unverified against a live account - see README.
    """

    name = "meko-cloud"
    ENDPOINT = "https://mcp.mekodata.ai/mcp"

    def __init__(self, api_key: str | None = None,
                 datapack_id: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("MEKO_API_KEY", "")
        self.datapack_id = datapack_id or os.environ.get("MEKO_DATAPACK_ID", "")
        if not self.api_key:
            raise RuntimeError("MEKO_API_KEY is not set")
        self._rpc_id = 0
        self._session_id: str | None = None
        self._initialize()

    def _rpc(self, method: str, params: dict) -> dict:
        self._rpc_id += 1
        body = json.dumps({"jsonrpc": "2.0", "id": self._rpc_id,
                           "method": method, "params": params}).encode()
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "User-Agent": "secondshift/0.1",
                   "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(self.ENDPOINT, data=body, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self._session_id = sid
            raw = resp.read().decode("utf-8", "replace")
        # streamable HTTP may answer as SSE; take the last data: line
        if raw.lstrip().startswith(("event:", "data:")):
            lines = [ln[5:].strip() for ln in raw.splitlines()
                     if ln.startswith("data:")]
            raw = lines[-1] if lines else "{}"
        payload = json.loads(raw) if raw.strip() else {}
        if "error" in payload:
            raise RuntimeError(f"Meko MCP error: {payload['error']}")
        return payload.get("result", {})

    def _initialize(self) -> None:
        self._rpc("initialize", {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "secondshift", "version": "0.1"}})

    def _call(self, tool: str, arguments: dict) -> dict:
        if self.datapack_id:
            arguments = {**arguments, "datapack_id": self.datapack_id}
        result = self._rpc("tools/call", {"name": tool, "arguments": arguments})
        # MCP tools return content blocks; Meko returns JSON text blocks
        for block in result.get("content", []):
            if block.get("type") == "text":
                try:
                    return json.loads(block["text"])
                except (ValueError, KeyError):
                    return {"text": block["text"]}
        return result

    # -- interface ------------------------------------------------------
    def context_search(self, query: str, agent_id: str,
                       limit: int = 5) -> list[MemoryHit]:
        data = self._call("context_search", {
            "query": query, "agent_id": agent_id, "limit": limit})
        hits: list[MemoryHit] = []
        for bucket in ("memory", "knowledge_base", "conversation"):
            section = data.get(bucket) or {}
            rows = section.get("results", []) if isinstance(section, dict) else section
            for row in rows or []:
                hits.append(MemoryHit(
                    str(row.get("id") or row.get("memory_id") or ""),
                    str(row.get("text") or row.get("content") or ""),
                    float(row.get("score") or 0.0),
                    str(row.get("agent_id") or ""), {}, bucket))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:limit]

    def memory_add(self, text: str, agent_id: str,
                   metadata: dict | None = None) -> str:
        data = self._call("memory_add", {
            "text": text, "agent_id": agent_id, "metadata": metadata or {}})
        return str(data.get("id") or data.get("memory_id") or "")

    def memory_update(self, memory_id: str, text: str, agent_id: str) -> None:
        self._call("memory_update", {"memory_id": memory_id, "text": text,
                                     "agent_id": agent_id})

    def memory_promote(self, memory_ids: list[str], agent_id: str) -> list[str]:
        self._call("memory_promote", {"memory_ids": memory_ids,
                                      "agent_id": agent_id})
        return list(memory_ids)

    def conversation_create(self, title: str, agent_id: str,
                            session_id: str | None = None) -> str:
        data = self._call("conversation_create", {
            "title": title, "agent_id": agent_id, "session_id": session_id})
        return str(data.get("id") or data.get("conversation_id") or session_id or "")

    def conversation_add_message(self, conversation_id: str, input: str,
                                 output: str, agent_id: str) -> None:
        self._call("conversation_add_message", {
            "conversation_id": conversation_id, "input": input,
            "output": output, "agent_id": agent_id})

    def track_token_usage(self, conversation_id: str, name: str,
                          input_tokens: int, output_tokens: int,
                          model: str = "simulated") -> None:
        self._call("track_token_usage", {
            "conversation_id": conversation_id, "name": name,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens, "model": model})


def make_backend() -> LocalBackend | MekoBackend:
    """MEKO_API_KEY set -> Meko Cloud; otherwise the local backend."""
    if os.environ.get("MEKO_API_KEY"):
        return MekoBackend()
    return LocalBackend()
