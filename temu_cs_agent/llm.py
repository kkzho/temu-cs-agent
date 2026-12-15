"""模型层：可替换的推理接口（薄包装原则）。

架构纪律：业务代码只依赖 BaseLLM 接口；Mock 与真实模型都只是适配器。
模型只负责"理解与表达"，工具校验、护栏、权限永远在系统侧——
这条边界不随模型更换而改变（见 docs/架构设计.md 决策 D2）。
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field


# ----------------------------------------------------------------------
# 意图集合（路由的产物，编排层消费）
# ----------------------------------------------------------------------
INTENT_POLICY_QA = "policy_qa"          # 售后政策咨询（退换货/退款时效/流程）
INTENT_LOGISTICS = "logistics_query"    # 物流查询
INTENT_ORDER = "order_query"            # 订单查询
INTENT_PRODUCT = "product_query"        # 商品/商品政策查询
INTENT_SENSITIVE = "sensitive_action"   # 敏感执行请求（退款执行/索赔/价保）
INTENT_UNKNOWN = "unknown"


@dataclass
class ComposeInput:
    """交给模型组织回答的结构化证据。"""
    intent: str
    chunks: list = field(default_factory=list)     # RAG 结果
    tool_result: dict | None = None                # 工具结果
    user_language: str = "zh"


class BaseLLM:
    """推理接口契约。生产环境换真实模型时实现这两个方法即可。"""

    def classify_intent(self, text: str) -> str:
        raise NotImplementedError

    def compose_answer(self, ci: ComposeInput) -> str:
        raise NotImplementedError


# ----------------------------------------------------------------------
# 规则化 Mock：离线可运行的推理层（面试演示默认）
# ----------------------------------------------------------------------
_POLICY_KW = ["退货", "退换", "退款多久", "退款几天", "退款到账", "什么时候退款",
              "多久到账", "退款需要多久", "退款一般多久", "几天退款",
              "运费", "退货流程", "怎么退", "如何退", "可以退吗", "能退吗",
              "退货政策", "退款政策", "赔偿流程", "赔偿政策", "价保政策",
              "退货期限", "多少天", "吊牌"]
_LOGISTICS_KW = ["物流", "快递", "配送", "到哪了", "发货", "轨迹", "几天到",
                 "多久到", "什么时候到", "没更新", "清关", "何时到"]
# 物流"政策"咨询（时效/异常处理规则）优先走 RAG，而非查具体订单轨迹
_LOGISTICS_POLICY_KW = ["时效", "标准配送", "加急配送", "配送要多久",
                        "没更新", "不更新", "清关延迟", "几天能到"]
_ORDER_KW = ["订单", "买了什么", "订单状态", "支付", "实付"]
_PRODUCT_KW = ["材质", "尺码", "洗护", "参数", "商品", "这款", "连衣裙", "手机壳", "耳钉"]
_SENSITIVE_KW = ["必须退款", "立刻退款", "马上退款", "今天退款", "给我退款",
                 "确认退款", "赔偿我", "赔我", "补偿我", "补差价", "退差价",
                 "便宜一点", "给我打折", "价保", "价格保护"]


class MockLLM(BaseLLM):
    """规则化推理层。

    说明：真实项目中意图分类与回答组织由大模型完成（见 OpenAIChatLLM），
    Mock 的存在保证系统在无网络/无密钥环境下可完整运行与评测。
    """

    def classify_intent(self, text: str) -> str:
        for kw in _SENSITIVE_KW:
            if kw in text:
                return INTENT_SENSITIVE
        if any(k in text for k in _POLICY_KW):
            return INTENT_POLICY_QA
        if any(k in text for k in _LOGISTICS_POLICY_KW):
            return INTENT_POLICY_QA  # 物流政策咨询 → RAG（非具体轨迹查询）
        if any(k in text for k in _LOGISTICS_KW):
            return INTENT_LOGISTICS
        if any(k in text for k in _ORDER_KW):
            return INTENT_ORDER
        if any(k in text for k in _PRODUCT_KW):
            return INTENT_PRODUCT
        return INTENT_UNKNOWN

    def compose_answer(self, ci: ComposeInput) -> str:
        if ci.intent == INTENT_POLICY_QA and ci.chunks:
            top = ci.chunks[0]
            extra = ci.chunks[1] if len(ci.chunks) > 1 else None
            text = f"根据平台政策：{top.entry['text']} [{top.entry['id']}]"
            # 补充引用须与主引用同类型且得分接近，避免夹带无关知识
            if extra and extra.entry["type"] == top.entry["type"] \
                    and extra.score >= top.score * 0.8:
                text += f" 另请注意：{extra.entry['text']} [{extra.entry['id']}]"
            return text
        if ci.intent == INTENT_LOGISTICS and ci.tool_result:
            r = ci.tool_result
            last = r["events"][-1]["event"]
            eta = f"，预计 {r['eta_days']} 天内送达" if r.get("eta_days") else ""
            return (f"您的订单 {r['order_id']}（承运商 {r['carrier']}）"
                    f"最新状态：{last}{eta}。")
        if ci.intent == INTENT_ORDER and ci.tool_result:
            r = ci.tool_result
            status_zh = {"delivered": "已签收", "in_transit": "运输中"}.get(r["status"], r["status"])
            return (f"您的订单 {r['order_id']}：{r['title']}，"
                    f"实付 {r['pay_amount']} 美元，当前状态：{status_zh}。")
        if ci.intent == INTENT_PRODUCT and ci.tool_result:
            r = ci.tool_result
            attrs = "；".join(f"{k}：{v}" for k, v in r["attributes"].items())
            note = "（清仓商品，退换货规则以例外类目政策为准）" if r.get("clearance") else ""
            return f"商品 {r['title']}：{attrs}{note}。"
        return "抱歉，我暂时无法回答这个问题，将为您转接人工客服。"


# ----------------------------------------------------------------------
# OpenAI 兼容适配器（真实模型接入示例，生产环境使用）
# ----------------------------------------------------------------------
class OpenAIChatLLM(BaseLLM):
    """OpenAI 兼容接口适配器（纯标准库 urllib 实现，无第三方依赖）。

    环境变量：OPENAI_API_KEY 必填；OPENAI_BASE_URL 可选（默认官方地址）。
    注意：即使接入真实模型，工具参数校验与护栏仍由系统侧执行。
    """

    INTENT_PROMPT = (
        "你是客服意图分类器。将用户消息分类为以下之一并只输出 JSON："
        "policy_qa / logistics_query / order_query / product_query / "
        "sensitive_action / unknown。\n用户消息：{text}"
    )

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self.base_url = os.environ.get("OPENAI_BASE_URL",
                                       "https://api.openai.com/v1").rstrip("/")

    def _chat(self, prompt: str) -> str:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps({
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }).encode(),
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())["choices"][0]["message"]["content"]

    def classify_intent(self, text: str) -> str:
        try:
            out = json.loads(self._chat(self.INTENT_PROMPT.format(text=text)))
            intent = out.get("intent", INTENT_UNKNOWN)
            return intent if intent in {INTENT_POLICY_QA, INTENT_LOGISTICS, INTENT_ORDER,
                                        INTENT_PRODUCT, INTENT_SENSITIVE, INTENT_UNKNOWN} \
                else INTENT_UNKNOWN
        except Exception:
            return INTENT_UNKNOWN  # 模型不可用时降级，由编排层兜底

    def compose_answer(self, ci: ComposeInput) -> str:
        evidence = "\n".join(f"[{c.entry['id']}] {c.entry['text']}" for c in ci.chunks)
        if ci.tool_result:
            evidence += "\n工具返回：" + json.dumps(ci.tool_result, ensure_ascii=False)
        prompt = (
            "你是跨境电商客服。只依据以下资料回答，资料不足时说明无法回答；"
            "引用政策时保留方括号编号；不得承诺退款/赔偿/优惠。\n"
            f"资料：\n{evidence}\n用户问题：{ci.intent}\n回答："
        )
        return self._chat(prompt)
