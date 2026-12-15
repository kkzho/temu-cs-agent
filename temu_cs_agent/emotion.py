"""情绪识别与升级模块（编排层前置检查）。

设计（面试要点）：
  怒气分 = 词表命中加权 + 会话内重复投诉加权 + 标点强度；
  达到阈值 → 优先转资深客服（高优先级队列），而不是继续让 AI 应答。
  每一次升级都带可解释的触发词（写入 trace，可复盘、可申诉）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config

# 怒气词表（权重 1-4）。生产环境由标注数据迭代，此处为演示基线。
ANGER_LEXICON = {
    # 中文
    "投诉": 3, "差评": 2, "垃圾": 3, "骗子": 4, "举报": 3, "曝光": 3,
    "12315": 4, "工商": 3, "消协": 3, "律师函": 4, "退一赔三": 3,
    "气死": 3, "忍无可忍": 4, "再不解决": 3, "最后一次": 2, "什么破": 3,
    "太过分": 2, "无法无天": 4, "黑心": 3,
    # 英文
    "scam": 4, "fraud": 4, "unacceptable": 3, "ridiculous": 3,
    "furious": 3, "disgusting": 4, "lawsuit": 4, "report you": 3,
    "complaint": 2, "terrible": 2,
}

# 投诉意图短语（同时计入会话投诉频次）
COMPLAINT_PHRASES = ["投诉", "举报", "曝光", "差评", "12315", "工商", "消协",
                     "律师", "complain", "complaint", "report you", "lawsuit"]


@dataclass
class EmotionResult:
    score: int
    level: str                      # calm / watch / escalate
    triggers: list = field(default_factory=list)
    is_complaint_intent: bool = False


def analyze(text: str, session_complaints: int = 0) -> EmotionResult:
    """对单条消息做情绪打分。

    session_complaints：本会话此前已出现的投诉意图次数（重复投诉升级权重）。
    """
    lower = text.lower()
    score = 0
    triggers = []

    for word, weight in ANGER_LEXICON.items():
        if word in lower:
            score += weight
            triggers.append(f"{word}(+{weight})")

    # 重复投诉：每多一次投诉意图 +COMPLAINT_REPEAT_WEIGHT
    if session_complaints > 0:
        extra = session_complaints * config.COMPLAINT_REPEAT_WEIGHT
        score += extra
        triggers.append(f"重复投诉x{session_complaints}(+{extra})")

    # 标点强度：连续感叹号/问号，最多 +2
    punct = len(text) - len(text.replace("!", "").replace("！", ""))
    if punct >= 2:
        score += min(punct - 1, 2)
        triggers.append(f"强烈标点(+{min(punct - 1, 2)})")

    is_complaint = any(p in lower for p in COMPLAINT_PHRASES)

    if score >= config.EMOTION_ESCALATE_SCORE:
        level = "escalate"
    elif score >= config.EMOTION_WATCH_SCORE:
        level = "watch"
    else:
        level = "calm"

    return EmotionResult(score=score, level=level, triggers=triggers,
                         is_complaint_intent=is_complaint)
