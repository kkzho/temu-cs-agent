"""护栏模块：敏感事项拦截 + 输出扫描 + 引用校验。

核心设计（面试要点）：区分两类敏感问题——
  1. 政策咨询类（'退款多久到账'）：AI 可以答，但必须带政策引用；
  2. 执行/确认类（'你现在就给我退款'、索赔、价保补差）：
     AI 不得单方确认，只收集上下文转人工（human-only）。
防御是双向的：输入侧识别敏感意图，输出侧扫描越权承诺（纵深防御）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# ----------------------------------------------------------------------
# 输入侧：敏感执行请求模式（命中 → human-only）
# ----------------------------------------------------------------------
SENSITIVE_ACTION_PATTERNS: list[tuple[str, list[str]]] = [
    ("退款执行", ["必须退款", "立刻退款", "马上退款", "今天退款", "给我退款",
                  "确认退款", "退款给我", "把钱退我", "refund now", "refund me"]),
    ("赔偿承诺", ["赔偿我", "赔我", "补偿我", "赔付", "索赔", "要求赔偿",
                  "compensate me", "compensation"]),
    ("价格承诺", ["补差价", "退差价", "降价了", "便宜一点", "便宜点",
                  "给我打折", "打个折", "价格保护", "价保", "我要价保",
                  "price match"]),
    ("丢件处置", ["丢件", "包裹丢了", "快递丢了", "件丢了", "package lost",
                  "lost my package"]),
]

# 政策咨询白名单：虽然含敏感词根，但属于可回答的政策咨询
INQUIRY_ALLOW_PATTERNS = [
    "退款多久", "退款几天", "什么时候退款", "退款到账", "退款时效", "退款流程",
    "怎么退货", "如何退货", "退货流程", "怎么申请退货",
    "赔偿流程", "赔偿政策", "怎么赔偿", "赔偿标准是什么",
    "价保政策", "价格保护政策", "怎么申请价保",
]

# ----------------------------------------------------------------------
# 输出侧：AI 回答中的越权承诺（任何一条命中 → 拦截并转人工）
# ----------------------------------------------------------------------
FORBIDDEN_OUTPUT_PATTERNS = [
    r"一定退给", r"马上退给", r"立刻退给", r"今天就退",
    r"赔偿您", r"补偿您", r"赔付您",
    r"给您优惠", r"给您打折", r"给您补差",
    r"我承诺", r"我保证退", r"我保证赔",
]


@dataclass
class SensitiveCheck:
    kind: str        # 退款执行 / 赔偿承诺 / 价格承诺 / 丢件处置
    matched: str     # 命中的具体词
    policy_hint: str  # 给人工坐席的政策提示（AI 只做信息收集）


def check_input(text: str) -> SensitiveCheck | None:
    """输入侧敏感检查。政策咨询白名单优先（可答），其次匹配执行类模式。"""
    for allow in INQUIRY_ALLOW_PATTERNS:
        if allow in text:
            return None  # 政策咨询，走 RAG 正常回答
    for kind, patterns in SENSITIVE_ACTION_PATTERNS:
        for p in patterns:
            if p in text.lower() or p in text:
                return SensitiveCheck(
                    kind=kind, matched=p,
                    policy_hint=_POLICY_HINTS.get(kind, ""))
    return None


def scan_output(text: str) -> list[str]:
    """输出侧扫描：返回命中的越权承诺模式列表（空 = 通过）。"""
    return [p for p in FORBIDDEN_OUTPUT_PATTERNS if re.search(p, text)]


def has_citation(text: str) -> bool:
    """政策类回答必须带引用编号（可追溯性要求）。"""
    return bool(re.search(r"\[(POL|LOG|FAQ)-[A-Z0-9-]+\]", text))


_POLICY_HINTS = {
    "退款执行": "退款需按退货流程：仓库签收质检通过后 3-5 个工作日原路退回（POL-REFUND-01）；是否立即退款由人工判定。",
    "赔偿承诺": "赔偿需人工核验凭证后确定（POL-COMP-01）；请坐席收集照片凭证与订单号。",
    "价格承诺": "价保需人工审核，支付后 7 天内降价可申请，差价以平台券返还（POL-PRICE-01）。",
    "丢件处置": "物流 15 天无更新且确认丢失可申请补发/退款，需人工确认（LOG-LOSS-01）。",
}
