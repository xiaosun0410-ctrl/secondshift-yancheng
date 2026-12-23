"""盐城版 Demo：制造业售后，同一故障只解决一次。

运行： python3 -m app.demo_yancheng
本地后端、无需账号。OPC 平台模型 adapter 以 dry-run 演示接入点
（未注册未真连，见 opc_adapter.py 诚实声明）。
"""
from __future__ import annotations

from .agents import SupportFleet
from .manufacturing import CHANGED_FIX_CN, build_tickets_cn
from .memory_backend import LocalBackend
from .opc_adapter import OpcModelClient
from .tickets import Ticket

AGENTS_CN = ["一线-agent", "专家-agent"]  # 轮班接单


def run_demo_cn(verbose: bool = True) -> SupportFleet:
    fleet = SupportFleet(LocalBackend())
    tickets = build_tickets_cn()
    wrong_reuse = 0

    if verbose:
        print("SecondShift 盐城版 Demo — 制造业售后共享记忆治理")
        print(f"{len(tickets)} 张合成工单，12 类故障，两个 agent 轮班接单\n")

    for i, ticket in enumerate(tickets):
        agent = AGENTS_CN[i % len(AGENTS_CN)]
        res = fleet.handle(ticket, agent)
        if res.path == "memory-reuse" and res.answer != ticket.true_fix:
            wrong_reuse += 1
        if verbose:
            mark = "记忆直答" if res.path == "memory-reuse" else "从零排查"
            print(f"{mark} {ticket.ticket_id} [{agent}] "
                  f"{ticket.issue_key:<36} 步数={res.steps} "
                  f"token={res.tokens}"
                  + (f" 治理={res.steward_action}" if res.steward_action
                     else f" 记忆={res.memory_id}"))

    if verbose:
        print("\n-- 人工专家升级：变频器过流新安全规程生效 --")
    esc = fleet.escalate_fix_change(CHANGED_FIX_CN)
    if verbose:
        print(f"流程变更 {esc.ticket_id} [专家-agent] "
              f"治理={esc.steward_action} 记忆={esc.memory_id}")
        for line in fleet.steward.log:
            if any(k in line for k in
                   ("supersede", "promoted", "duplicate", "tombstone")):
                print(f"  治理日志: {line}")

    after = fleet.handle(Ticket(
        "YC-AFTER", "变频器又报过流了，能不能直接复位重启",
        "inverter-overcurrent", CHANGED_FIX_CN.true_fix), "一线-agent")
    if verbose:
        print(f"\n流程变更后同类工单: {after.ticket_id} 路径={after.path}")
        print(f"  答复: {after.answer}")
        assert "断电挂牌" in after.answer, "旧流程被复活了！"
        assert "记录报警代码后复位重启" not in after.answer
        print("  OK：答新规程，旧修复已墓碑化、未复活")

    # OPC 平台模型接入点演示（dry-run，未真连）
    opc = OpcModelClient()
    if verbose:
        print("\n-- OPC 社区平台模型接入点（dry-run，未注册未真连）--")
        print("工单理解:", opc.understand_ticket(tickets[0].customer_text))
        print("答案生成:", opc.generate_answer(
            tickets[12].customer_text, tickets[12].true_fix))
        print("调用记录（脱敏格式）:", opc.call_log())

    m = fleet.metrics()
    if verbose:
        print("\n== 结果汇总 ==")
        print(f"处理工单            : {m['tickets']}")
        print(f"从零排查            : {m['solved_from_scratch']}")
        print(f"记忆直答            : {m['memory_reuse']}")
        print(f"答错复用            : {wrong_reuse}")
        print(f"平均步数 首单/重复  : {m['avg_steps_first']} / "
              f"{m['avg_steps_repeat']}")
        print(f"平均token 首单/重复 : {m['avg_tokens_first']} / "
              f"{m['avg_tokens_repeat']}（{m['token_reduction_x']}x，"
              f"成本模型口径，非实测账单）")
        print(f"记忆库条数          : {m['memories_stored']}"
              f"（36 单 → 12 类故障，零重复存储）")
        print(f"晋升集体记忆        : {m['promoted_to_collective']}")
    assert wrong_reuse == 0, f"出现 {wrong_reuse} 次答错复用"
    return fleet


if __name__ == "__main__":
    run_demo_cn()
