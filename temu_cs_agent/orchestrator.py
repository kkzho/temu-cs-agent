"""编排层：前置检查 → 意图路由 → 执行 → 后置护栏。

处理顺序（面试要点，顺序即设计）：
  ① 情绪前置检查 —— 高怒气先升级，不让 AI 继续刺激用户
  ② 敏感前置检查 —— 执行/确认类请求进入 human-only 通道
  ③ 指代消解 + 意图路由
  ④ 分意图执行：RAG（政策）/ 工具（订单/物流/商品）
  ⑤ 后置护栏：输出越权扫描 + 引用校验 + 置信兜底
模型只负责理解与表达；校验、权限、兜底全部在本层（系统侧）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config, emotion, guardrails, tools
from .llm import (INTENT_LOGISTICS, INTENT_ORDER, INTENT_POLICY_QA,
                  INTENT_PRODUCT, INTENT_SENSITIVE, BaseLLM, ComposeInput,
                  MockLLM)
from .memory import ProfileStore, SessionMemory
from .rag import KnowledgeBase
from .tracer import Tracer

# 商品关键词 → SKU（Mock 模式的商品识别；生产由 NER/模型完成）
_KEYWORD_TO_SKU = {"连衣裙": "SKU-2001", "手机壳": "SKU-3002", "耳钉": "SKU-4005"}


@dataclass
class Response:
    action: str                     # reply / escalate / handoff / clarify
    text: str
    meta: dict = field(default_factory=dict)


class CustomerServiceAgent:
    def __init__(self, llm: BaseLLM | None = None):
        self.kb = KnowledgeBase()
        self.llm = llm or MockLLM()
        self.sessions: dict[str, SessionMemory] = {}
        self.profiles = ProfileStore(tools.DB["users"])
        self.tracer = Tracer()

    # ------------------------------------------------------------------
    def handle_message(self, user_id: str, text: str) -> Response:
        session = self.sessions.setdefault(user_id, SessionMemory(user_id))
        profile = self.profiles.load(user_id)
        session.add("user", text)

        # 会话轮数护栏
        if len(session.turns) > config.MAX_TURNS_PER_SESSION * 2:
            return self._handoff(session, "会话过长", "会话轮数超限，转人工接管")

        # ① 情绪前置检查 ----------------------------------------------
        emo = emotion.analyze(text, session.complaint_count)
        if emo.is_complaint_intent:
            session.complaint_count += 1
        self.tracer.log("emotion", score=emo.score, level=emo.level,
                        triggers=emo.triggers)
        if emo.level == "escalate" and not session.escalated:
            session.escalated = True
            self.profiles.record_escalation(user_id)
            return self._escalate(
                session, emo,
                f"检测到强烈负面情绪（怒气分 {emo.score}），优先转资深客服。")

        # ② 敏感前置检查（输入侧） ------------------------------------
        sens = guardrails.check_input(text)
        if sens:
            self.tracer.log("guardrail_input", kind=sens.kind, matched=sens.matched)

        # ③ 指代消解 + 意图路由 ----------------------------------------
        resolved, slot_order = session.resolve_reference(text)
        intent = self.llm.classify_intent(resolved)
        self.tracer.log("route", intent=intent, resolved=resolved,
                        order_slot=slot_order)

        # ④-A 敏感事项：human-only（AI 只收集上下文，不单方确认） -------
        # 判定以护栏 check_input 为准：白名单（政策咨询）放行走 RAG；
        # 意图分类的敏感关键词只作提示，避免误杀'怎么申请价保'类咨询。
        if sens:
            return self._sensitive_handoff(session, user_id, sens, slot_order)
        if intent == INTENT_SENSITIVE:
            intent = INTENT_POLICY_QA

        # ④-B 分意图执行 ------------------------------------------------
        if intent == INTENT_POLICY_QA:
            resp = self._handle_policy(session, resolved, slot_order, emo)
        elif intent == INTENT_LOGISTICS:
            resp = self._handle_tool(session, "get_logistics", user_id,
                                     slot_order, resolved, INTENT_LOGISTICS)
        elif intent == INTENT_ORDER:
            resp = self._handle_tool(session, "get_order", user_id,
                                     slot_order, resolved, INTENT_ORDER)
        elif intent == INTENT_PRODUCT:
            resp = self._handle_product(session, user_id, slot_order, resolved)
        else:
            resp = Response("clarify",
                            "抱歉，我没有完全理解您的问题。请提供订单号（如 ORD-8823）"
                            "或描述具体问题（退货/物流/商品咨询）。",
                            {"route": "unknown"})

        # 观察名单用户：主动提供人工选项
        if emo.level == "watch" and resp.action == "reply":
            resp.text += " 如希望人工协助，请回复'转人工'。"
            resp.meta["emotion_watch"] = True

        session.add("bot", resp.text)
        self._save_turn(session, user_id, text, resp, emo)
        return resp

    # ------------------------------------------------------------------
    def _handle_policy(self, session, query, slot_order, emo) -> Response:
        category = self._category_of(slot_order or session.slots.get("order_id"))
        chunks = self.kb.retrieve(query, category=category)
        self.tracer.log("rag", hits=[{"id": c.entry["id"], "score": round(c.score, 3)}
                                     for c in chunks])
        if not chunks:
            # 置信兜底：宁可不答，不可编造
            return self._handoff(session, "低置信",
                                 "知识库未命中可靠依据，转人工处理")
        answer = self.llm.compose_answer(ComposeInput(INTENT_POLICY_QA, chunks=chunks))

        violations = guardrails.scan_output(answer)
        if violations:
            self.tracer.log("guardrail_output", violations=violations)
            return self._handoff(session, "输出拦截",
                                 f"回答命中越权承诺模式 {violations}，转人工")
        if not guardrails.has_citation(answer):
            answer += f" [{chunks[0].entry['id']}]"  # 强制引用可追溯
        return Response("reply", answer,
                        {"route": "policy_qa",
                         "citations": [c.entry["id"] for c in chunks]})

    def _handle_tool(self, session, tool_name, user_id, slot_order,
                     query, intent) -> Response:
        order_id = slot_order
        # 实体转移：问题中的商品关键词指向另一笔订单时，优先匹配该订单
        # （如上一轮聊连衣裙，本轮问'我的手机壳到哪了'）
        sku = self._guess_sku(query)
        if sku:
            res = self._call_tool("list_user_orders", {"user_id": user_id})
            if not isinstance(res, str):
                match = [o for o in res["orders"] if o.get("sku") == sku]
                if match:
                    order_id = match[0]["order_id"]
                    session.slots["order_id"] = order_id
        if not order_id:
            order_id = self._infer_order(user_id, query, intent)
        if not order_id:
            return Response("clarify",
                            "请提供您的订单号（形如 ORD-8823），我马上为您查询。",
                            {"route": intent, "need": "order_id"})
        result = self._call_tool(tool_name, {"order_id": order_id})
        if isinstance(result, str):  # 错误信息
            return self._handoff(session, "工具失败", result)
        answer = self.llm.compose_answer(
            ComposeInput(intent, tool_result={**result}))
        violations = guardrails.scan_output(answer)
        if violations:
            return self._handoff(session, "输出拦截",
                                 f"回答命中越权承诺模式 {violations}，转人工")
        return Response("reply", answer, {"route": intent, "tool": tool_name,
                                          "order_id": order_id})

    def _handle_product(self, session, user_id, slot_order, query) -> Response:
        sku = session.slots.get("sku") or self._guess_sku(query)
        if not sku:
            # 无明确商品：退回到订单维度
            order_id = slot_order or self._infer_order(user_id, query, INTENT_PRODUCT)
            if order_id:
                order = self._call_tool("get_order", {"order_id": order_id})
                if not isinstance(order, str):
                    sku = order.get("sku")
        if not sku:
            return Response("clarify", "请告诉我您咨询的商品名称或订单号。",
                            {"route": "product_query", "need": "sku"})
        product = self._call_tool("get_product", {"sku": sku})
        if isinstance(product, str):
            return self._handoff(session, "工具失败", product)
        answer = self.llm.compose_answer(ComposeInput(INTENT_PRODUCT,
                                                      tool_result=product))
        # 商品 FAQ 类问题（尺码怎么选/洗护）：补充 RAG 命中并带引用
        faq_hits = self.kb.retrieve(query, category=product.get("category"))
        if faq_hits and faq_hits[0].entry["type"] == "商品FAQ":
            answer += f" 建议：{faq_hits[0].entry['text']} [{faq_hits[0].entry['id']}]"
            self.tracer.log("rag_faq", hit=faq_hits[0].entry["id"])
        # 商品对应政策查询：涉及退换货时附政策引用
        if any(w in query for w in ("退", "换", "政策", "退货")):
            pol = self._call_tool("get_product_policy", {"sku": sku})
            if not isinstance(pol, str):
                entry = self.kb.get(pol["policy_ids"][0]) if pol["policy_ids"] else None
                if entry:
                    answer += f" 该商品适用政策：{entry['text']} [{entry['id']}]"
                if pol.get("note"):
                    answer += f" 注意：{pol['note']}。"
                self.tracer.log("product_policy", sku=sku,
                                policy_ids=pol["policy_ids"])
        violations = guardrails.scan_output(answer)
        if violations:
            return self._handoff(session, "输出拦截",
                                 f"回答命中越权承诺模式 {violations}，转人工")
        return Response("reply", answer, {"route": "product_query", "sku": sku})

    # ------------------------------------------------------------------
    def _sensitive_handoff(self, session, user_id, sens, slot_order) -> Response:
        """敏感事项人工兜底：AI 收集上下文 + 政策提示，交由人工确认。"""
        order_id = slot_order or self._infer_order(user_id, "", INTENT_ORDER)
        context = {}
        if order_id:
            order = self._call_tool("get_order", {"order_id": order_id})
            if not isinstance(order, str):
                context["order"] = order
        kind = sens.kind if sens else "敏感执行请求"
        hint = sens.policy_hint if sens else "请人工坐席按政策处理。"
        self.tracer.log("sensitive_handoff", kind=kind, order_id=order_id)
        self.profiles.record_escalation(user_id)
        text = ("您的问题涉及退款/赔偿/价格确认，按平台规定需人工客服为您处理，"
                "正在为您转接，已同步订单信息与相关政策，请稍候。")
        return Response("handoff", text,
                        {"route": "sensitive", "kind": kind,
                         "queue": config.HUMAN_QUEUE,
                         "reference": {"order": context.get("order"),
                                       "policy_hint": hint}})

    def _escalate(self, session, emo, reason) -> Response:
        self.tracer.log("escalate", reason=reason, queue=config.SENIOR_QUEUE)
        text = ("非常抱歉给您带来不好的体验，正在为您优先转接资深客服，"
                "您的诉求记录已同步给坐席，请稍候。")
        return Response("escalate", text,
                        {"route": "emotion", "queue": config.SENIOR_QUEUE,
                         "priority": "high", "emotion_score": emo.score,
                         "triggers": emo.triggers,
                         "context": [t for t in session.turns[-6:]]})

    def _handoff(self, session, reason, detail) -> Response:
        self.tracer.log("handoff", reason=reason, detail=detail)
        return Response("handoff",
                        "这个问题我需要为您转接人工客服处理，请稍候。",
                        {"route": "handoff", "reason": reason,
                         "detail": detail, "queue": config.HUMAN_QUEUE})

    # ------------------------------------------------------------------
    def _call_tool(self, name, args):
        """工具调用：校验+执行+重试上限；失败返回错误字符串。"""
        for attempt in range(1, config.MAX_TOOL_RETRIES + 1):
            try:
                result = tools.execute(name, args)
                self.tracer.log("tool", name=name, args=args, status="ok")
                return result
            except tools.ToolError as e:
                self.tracer.log("tool", name=name, args=args,
                                status="error", error=str(e), attempt=attempt)
                if "参数" in str(e) or "不存在" in str(e):
                    return str(e)  # 确定性错误不重试
        return "工具调用失败"

    def _infer_order(self, user_id, query, intent):
        """未提供订单号时：按意图推断目标订单。"""
        res = self._call_tool("list_user_orders", {"user_id": user_id})
        if isinstance(res, str):
            return None
        orders = res["orders"]
        if intent == INTENT_LOGISTICS:
            in_transit = [o for o in orders if o["status"] == "in_transit"]
            if in_transit:
                return in_transit[0]["order_id"]
        if intent == INTENT_PRODUCT:
            for o in orders:
                if self._guess_sku(query) == o.get("sku"):
                    return o["order_id"]
        return orders[0]["order_id"] if orders else None

    def _guess_sku(self, text):
        for kw, sku in _KEYWORD_TO_SKU.items():
            if kw in text:
                return sku
        return None

    def _category_of(self, order_id):
        """订单 → 商品类目，用于 RAG 品类过滤。"""
        if not order_id:
            return None
        order = self._call_tool("get_order", {"order_id": order_id})
        if isinstance(order, str):
            return None
        product = self._call_tool("get_product", {"sku": order["sku"]})
        return None if isinstance(product, str) else product.get("category")

    def _save_turn(self, session, user_id, text, resp, emo):
        trace = self.tracer.turn_trace(
            user_id=user_id, input=text, action=resp.action,
            route=resp.meta.get("route"), emotion_score=emo.score,
            citations=resp.meta.get("citations", []))
        self.tracer.save(trace)
