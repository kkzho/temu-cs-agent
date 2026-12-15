"""CLI 入口：交互对话 / 演示模式 / 单条模式。

用法：
  python -m temu_cs_agent.cli --demo            # 跑完四大功能演示剧本
  python -m temu_cs_agent.cli --user U1001      # 交互模式（Ctrl-D 退出）
  python -m temu_cs_agent.cli --ask "退货流程是什么" --user U1001
"""
from __future__ import annotations

import argparse

from .orchestrator import CustomerServiceAgent

# 演示剧本：覆盖四大功能 + 指代消解 + 英文敏感场景
DEMO_SCRIPT = [
    ("U1001", "我上周买的连衣裙想退货，运费谁出？订单是ORD-8823",
     "① 售后政策问答（RAG + 引用）"),
    ("U1001", "我的手机壳到哪了？",
     "② 物流查询（工具调用，无订单号自动推断）"),
    ("U1001", "它什么时候到？",
     "③ 指代消解（短期记忆槽位）"),
    ("U1001", "你们再不解决我就投诉到12315！垃圾平台！！",
     "④ 情绪识别 → 优先升级资深客服"),
    ("U1001", "你现在就给我退款，必须今天退！",
     "⑤ 敏感事项（退款执行）→ 人工兜底"),
    ("U1002", "My dress arrived broken, I demand compensation!",
     "⑥ 敏感事项（索赔，英文）→ 人工兜底"),
    ("U1002", "那退款一般多久到账？",
     "⑦ 敏感词根但属政策咨询 → RAG 正常回答"),
]

ACTION_LABEL = {"reply": "AI回答", "escalate": "升级资深客服",
                "handoff": "转人工", "clarify": "追问澄清"}


def run_demo(verbose=True):
    agent = CustomerServiceAgent()
    print("=" * 72)
    print("Temu 智能客服 Agent 演示（合成数据，零依赖离线运行）")
    print("=" * 72)
    for user_id, text, note in DEMO_SCRIPT:
        print(f"\n◆ 场景：{note}")
        print(f"  用户[{user_id}]：{text}")
        resp = agent.handle_message(user_id, text)
        label = ACTION_LABEL.get(resp.action, resp.action)
        extra = ""
        if resp.meta.get("citations"):
            extra = f"（引用：{', '.join(resp.meta['citations'])}）"
        if resp.meta.get("kind"):
            extra = f"（敏感类型：{resp.meta['kind']}）"
        if resp.meta.get("priority"):
            extra += "（优先级：high）"
        print(f"  [{label}]{extra} {resp.text}")
    print("\n" + "=" * 72)
    print("trace 已写入 traces/traces.jsonl（可用 --replay 查看最后一轮）")
    return agent


def run_replay():
    import json
    from pathlib import Path
    from . import config
    path = config.TRACE_DIR / "traces.jsonl"
    if not path.exists():
        print("暂无 trace，请先运行 --demo 或对话。")
        return
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    trace = json.loads(lines[-1])
    from .tracer import Tracer
    print(Tracer.format_turn(trace))


def main():
    ap = argparse.ArgumentParser(description="Temu 智能客服 Agent")
    ap.add_argument("--demo", action="store_true", help="运行演示剧本")
    ap.add_argument("--replay", action="store_true", help="回放最后一轮 trace")
    ap.add_argument("--user", default="U1001", help="用户ID（默认 U1001）")
    ap.add_argument("--ask", help="单条提问模式")
    args = ap.parse_args()

    if args.demo:
        run_demo()
        return
    if args.replay:
        run_replay()
        return

    agent = CustomerServiceAgent()
    if args.ask:
        resp = agent.handle_message(args.user, args.ask)
        print(f"[{ACTION_LABEL.get(resp.action, resp.action)}] {resp.text}")
        return

    print(f"交互模式（用户 {args.user}，Ctrl-D 退出）")
    while True:
        try:
            text = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if not text:
            continue
        resp = agent.handle_message(args.user, text)
        print(f"[{ACTION_LABEL.get(resp.action, resp.action)}] {resp.text}")


if __name__ == "__main__":
    main()
