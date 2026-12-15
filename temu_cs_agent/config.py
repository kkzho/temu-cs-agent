"""全局配置：所有阈值集中管理，评测调参只改这里。

面试要点：阈值不是拍脑袋——见 evals/run_eval.py 的校准说明与
docs/面试复盘报告.md 中"阈值怎么定的"追问预演。
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_FILE = BASE_DIR / "knowledge" / "policies.json"
MOCK_DB_FILE = BASE_DIR / "data" / "mock_db.json"
TRACE_DIR = BASE_DIR / "traces"

# ---------------------------------------------------------------- 模型
# "mock"：规则化推理（离线可运行，面试演示默认）
# "openai"：真实模型（需 OPENAI_API_KEY / OPENAI_BASE_URL，见 llm.py）
LLM_MODE = "mock"

# ---------------------------------------------------------------- RAG
RAG_TOP_K = 3            # 召回候选数（求不漏）
RAG_KEEP = 2             # 重排后进入上下文的条数（求排准）
RAG_THRESHOLD = 0.10     # 置信阈值：低于则不自动回答（在评测集上校准）

# ---------------------------------------------------------------- 情绪
EMOTION_ESCALATE_SCORE = 8   # ≥8 分：立即升级资深客服（高优先级）
EMOTION_WATCH_SCORE = 4      # 4-7 分：观察名单，话术软化并主动提供人工选项
COMPLAINT_REPEAT_WEIGHT = 2  # 会话内重复投诉意图的加权

# ---------------------------------------------------------------- 护栏
MAX_TURNS_PER_SESSION = 20   # 单会话轮数上限（防失控）
MAX_TOOL_RETRIES = 2         # 工具调用失败重试上限

# ---------------------------------------------------------------- 升级
SENIOR_QUEUE = "senior_cs_queue"     # 资深客服队列（情绪升级）
HUMAN_QUEUE = "human_cs_queue"       # 普通人工队列（敏感事项/低置信）
