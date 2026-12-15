"""记忆能力层：短期会话记忆 + 长期用户画像。

分层原则：
  短期（会话内）：对话历史 + 实体槽位（订单号）+ 指代消解 + 投诉计数
  长期（跨会话）：用户画像（价值分层/语言/升级历史）
隐私红线：支付、地址等敏感字段永不写入长期记忆（生产合规要求）。
"""
from __future__ import annotations

import re

ORDER_RE = re.compile(r"ORD-\d+")
SKU_RE = re.compile(r"SKU-\d+")


class SessionMemory:
    """短期记忆：会话结束即归档。"""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.turns: list[dict] = []
        self.slots: dict[str, str] = {}     # 本轮已识别实体
        self.complaint_count = 0            # 会话内投诉意图次数（情绪模块消费）
        self.escalated = False              # 是否已升级（防重复升级）

    def add(self, role: str, text: str) -> None:
        self.turns.append({"role": role, "text": text})
        # 实体抽取入槽（真实项目由 NER/LLM 完成）
        m = ORDER_RE.search(text)
        if m:
            self.slots["order_id"] = m.group(0)
        m = SKU_RE.search(text)
        if m:
            self.slots["sku"] = m.group(0)

    def resolve_reference(self, text: str) -> tuple[str, str | None]:
        """指代消解：'它/这个订单/我的包裹' → 槽位订单号。

        返回 (补全后文本, 订单号|None)。三条规则：
          1. 文本自带订单号 → 直接用（显式优先）；
          2. 有指代词且有槽位 → 补全并返回槽位订单；
          3. 否则返回 None —— 绝不把旧槽位泄漏给无指代的新问题。
        """
        m = ORDER_RE.search(text)
        if m:
            return text, m.group(0)
        order_id = self.slots.get("order_id")
        if order_id and any(p in text for p in ("它", "这个订单", "我的订单",
                                                "我的包裹", "包裹")):
            return f"{text}（指订单 {order_id}）", order_id
        return text, None


class ProfileStore:
    """长期记忆：用户画像（真实项目：KV/画像服务，敏感字段不入库）。"""

    def __init__(self, users: dict):
        self._store = {
            uid: {"tier": u.get("tier", "normal"),
                  "language": u.get("language", "zh"),
                  "past_escalations": 0}
            for uid, u in users.items()
        }

    def load(self, user_id: str) -> dict:
        return self._store.setdefault(
            user_id, {"tier": "normal", "language": "zh", "past_escalations": 0})

    def record_escalation(self, user_id: str) -> None:
        self.load(user_id)["past_escalations"] += 1
