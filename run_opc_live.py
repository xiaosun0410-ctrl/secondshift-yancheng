"""盐城平台模型真连测试序列：T1/T2 + 36 单全量。

经 custom.opencsg 连接器 helper 调用 OpenCSG AI Gateway，
密钥在安全存储，不进本文件/日志。输出脱敏调用记录 md。
运行：python3 run_opc_live.py（在 contextcon-app 目录）
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/home/hatch/workspace/custom-connectors/custom.opencsg/bin")
from opencsg_chat import chat  # noqa: E402

from app.agents import SupportFleet  # noqa: E402
from app.manufacturing import ISSUES_CN, build_tickets_cn  # noqa: E402
from app.memory_backend import LocalBackend  # noqa: E402

MODEL = "deepseek-v4.1-flash-1017"
UNDERSTAND_SYS = ("你是制造业售后工单理解助手。把报修文本归类到设备故障类型，"
                  "抽取设备、症状、已尝试处理三项，输出简洁中文。")
ANSWER_SYS = ("你是制造业售后工程师。只能依据给定的已验证修复记忆作答，"
              "不得编造步骤；记忆与工单不匹配时明确说不匹配。")

records: list[dict] = []


def call(purpose: str, system: str, user: str) -> dict:
    out = chat(system, user, model=MODEL, max_tokens=2048)
    for wait in (25, 40, 60):
        if out.get("status") != 429:
            break
        time.sleep(wait)
        out = chat(system, user, model=MODEL, max_tokens=2048)
    usage = out.get("usage") or {}
    records.append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "purpose": purpose,
        "model": out.get("model", MODEL),
        "status": out.get("status"),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "latency_ms": out.get("latency_ms", 0),
        "result": (out.get("content") or out.get("error", ""))[:120].replace("\n", " "),
    })
    return out


def bigrams(s: str) -> set:
    return {s[i:i + 2] for i in range(len(s) - 1)}


def main() -> None:
    summary: dict = {}

    # T1 工单理解：同类故障三种说法归类一致
    key, fix, phrasings = ISSUES_CN[0]
    with ThreadPoolExecutor(3) as ex:
        t1 = list(ex.map(lambda p: call("T1-ticket-understanding",
                                        UNDERSTAND_SYS, p), phrasings))
    t1_ok = all(o["ok"] and "注塑" in o["content"] and "飞边" in o["content"]
                for o in t1)
    summary["T1"] = {"ok": t1_ok,
                     "outputs": [o.get("content", "") for o in t1]}
    print("T1", t1_ok, flush=True)

    # T2 答案生成：命中直答 + 不匹配拒答
    hit = call("T2-answer-hit", ANSWER_SYS,
               f"工单：{phrasings[1]}\n已验证修复记忆：{fix}")
    miss = call("T2-answer-refusal", ANSWER_SYS,
                f"工单：{ISSUES_CN[2][2][0]}\n已验证修复记忆：{fix}")
    hit_ok = hit["ok"] and "锁模力" in hit["content"]
    miss_ok = miss["ok"] and "不匹配" in miss["content"]
    summary["T2"] = {"hit_ok": hit_ok, "refusal_ok": miss_ok,
                     "hit_output": hit.get("content", ""),
                     "refusal_output": miss.get("content", "")}
    print("T2", hit_ok, miss_ok, flush=True)

    # 36 单全量：本地治理层定路径，平台模型做理解+直答生成
    fleet = SupportFleet(LocalBackend())
    tickets = build_tickets_cn()
    paths = []
    for i, t in enumerate(tickets):
        res = fleet.handle(t, ["一线-agent", "专家-agent"][i % 2])
        paths.append((t, res))

    def understand(pair):
        t, _ = pair
        return call("36-understanding", UNDERSTAND_SYS, t.customer_text)

    with ThreadPoolExecutor(3) as ex:
        understandings = list(ex.map(understand, paths))

    reuse_pairs = [(t, r) for t, r in paths if r.path == "memory-reuse"]

    def generate(pair):
        t, _ = pair
        return call("36-answer-generation", ANSWER_SYS,
                    f"工单：{t.customer_text}\n已验证修复记忆：{t.true_fix}")

    with ThreadPoolExecutor(3) as ex:
        answers = list(ex.map(generate, reuse_pairs))

    wrong = 0
    for (t, _), ans in zip(reuse_pairs, answers):
        if not ans["ok"]:
            wrong += 1
            continue
        overlap = len(bigrams(ans["content"]) & bigrams(t.true_fix))
        if overlap < 8 or "不匹配" in ans["content"]:
            wrong += 1
    m = fleet.metrics()
    summary["full36"] = {
        "tickets": len(tickets),
        "understanding_ok": sum(1 for o in understandings if o["ok"]),
        "memory_reuse": len(reuse_pairs),
        "answer_ok": sum(1 for o in answers if o["ok"]),
        "wrong_reuse": wrong,
        "memories_stored": m["memories_stored"],
        "promoted": m["promoted_to_collective"],
    }
    print("36", summary["full36"], flush=True)

    total_pt = sum(r["prompt_tokens"] for r in records)
    total_ct = sum(r["completion_tokens"] for r in records)
    summary["calls"] = {
        "total": len(records),
        "ok": sum(1 for r in records if r["status"] == 200),
        "prompt_tokens": total_pt,
        "completion_tokens": total_ct,
        "avg_latency_ms": int(sum(r["latency_ms"] for r in records)
                              / max(len(records), 1)),
    }
    with open("/tmp/opc_live_result.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f,
                  ensure_ascii=False, indent=1)
    print(json.dumps(summary["calls"], ensure_ascii=False))


if __name__ == "__main__":
    main()
