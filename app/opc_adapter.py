"""开放盐城 OPC 社区平台模型 adapter（赛期新增，初赛拟接入方案）。

平台形态已于 2026-12-23 核官方文档（Model API Quickstart）：
OpenCSG AI Gateway，OpenAI 兼容，base_url=https://opencsg.com/aigateway/v1，
鉴权 Authorization: Bearer gw-sk-...（账号设置→API Keys 创建，只显示一次，
勿用 Git Access Token）。模型名以 API Market 模型卡 Example request 为准，
官方示例 deepseek-v4.1-flash-1017。
本 adapter 按 OpenAI 兼容协议写：核心功能「工单理解 + 修复答案生成」
通过社区平台模型调用，记忆治理层（查重/取代/晋升）留在本地。

诚实声明：参赛账号已注册（@burdol2026）但密钥未建，本 adapter
**未经真连验证**。无 OPC_API_KEY 时进入 dry-run：只生成并打印将要发送
的请求结构与脱敏调用记录格式，不发任何网络请求、不假装调用成功。
注册拿到主账号与 Token 券后，设置三个环境变量即可真连：

    OPC_API_KEY    平台 API Key（gw-sk- 前缀，只走环境变量/安全页）
    OPC_BASE_URL   可选，默认 https://opencsg.com/aigateway/v1
    OPC_MODEL      可选，默认 deepseek-v4.1-flash-1017（官方示例模型）

复赛要求：平台模型成功调用记录 + ≥2 条测试记录 + 运行成本说明。
call_log() 输出的记录即按此格式设计（脱敏：不含密钥与客户信息）。
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field


@dataclass
class OpcCallRecord:
    ts: str
    model: str
    purpose: str            # ticket-understanding | answer-generation
    prompt_chars: int
    completion_chars: int
    latency_ms: int
    status: str             # ok | dry-run | error
    est_cost_cny: float = 0.0   # 按控制台单价回填，dry-run 为 0
    prompt_tokens: int = 0      # 真连时取响应 usage
    completion_tokens: int = 0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class OpcModelClient:
    base_url: str = field(default_factory=lambda: os.environ.get(
        "OPC_BASE_URL", "https://opencsg.com/aigateway/v1"))
    api_key: str = field(
        default_factory=lambda: os.environ.get("OPC_API_KEY", ""))
    model: str = field(default_factory=lambda: os.environ.get(
        "OPC_MODEL", "deepseek-v4.1-flash-1017"))
    records: list[OpcCallRecord] = field(default_factory=list)

    @property
    def connected(self) -> bool:
        return bool(self.api_key)

    # ------------------------------------------------------------------
    def _chat(self, purpose: str, system: str, user: str) -> str:
        payload = {
            "model": self.model or "<控制台选定的中文模型>",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
            "max_tokens": 512,  # 控成本：工单理解/短答足够
        }
        if not self.connected:
            # dry-run：不发请求，只留记录格式与请求结构预览
            self.records.append(OpcCallRecord(
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"),
                model=payload["model"], purpose=purpose,
                prompt_chars=len(system) + len(user),
                completion_chars=0, latency_ms=0, status="dry-run"))
            return ("[dry-run 未真连] 将调用 OPC 平台模型 "
                    f"({purpose})，请求结构: "
                    + json.dumps(payload, ensure_ascii=False)[:220] + "…")
        root = self.base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        req = urllib.request.Request(
            root + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            status = "ok"
        except Exception as exc:  # 真连失败如实抛，不假装成功
            self.records.append(OpcCallRecord(
                ts=time.strftime("%Y-%m-%dT%H:%M:%S"), model=self.model,
                purpose=purpose, prompt_chars=len(system) + len(user),
                completion_chars=0,
                latency_ms=int((time.time() - t0) * 1000),
                status=f"error: {exc}"))
            raise
        self.records.append(OpcCallRecord(
            ts=time.strftime("%Y-%m-%dT%H:%M:%S"), model=self.model,
            purpose=purpose, prompt_chars=len(system) + len(user),
            completion_chars=len(text),
            latency_ms=int((time.time() - t0) * 1000), status=status,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0))))
        return text

    # -- 核心功能 1：工单理解（故障归类 + 关键症状抽取） ----------------
    def understand_ticket(self, ticket_text: str) -> str:
        return self._chat(
            "ticket-understanding",
            "你是制造业售后工单理解助手。把报修文本归类到设备故障类型，"
            "抽取设备、症状、已尝试处理三项，输出简洁中文。",
            ticket_text)

    # -- 核心功能 2：基于共享记忆生成修复答案 --------------------------
    def generate_answer(self, ticket_text: str, remembered_fix: str) -> str:
        return self._chat(
            "answer-generation",
            "你是制造业售后工程师。只能依据给定的已验证修复记忆作答，"
            "不得编造步骤；记忆与工单不匹配时明确说不匹配。",
            f"工单：{ticket_text}\n已验证修复记忆：{remembered_fix}")

    def call_log(self) -> list[dict]:
        return [r.as_dict() for r in self.records]
