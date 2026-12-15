"""Temu 智能客服 Agent（模拟训练项目）。

包结构对应 docs/架构设计.md 的分层职责：
  orchestrator  编排层：前置检查 → 意图路由 → 执行 → 后置护栏
  rag           能力层：政策知识检索（切分/向量化/召回/重排/阈值）
  tools         能力层：订单/物流/商品/用户查询（参数校验 + 权限）
  memory        能力层：短期会话记忆 + 长期用户画像
  emotion       编排层：情绪识别与升级
  guardrails    编排层：敏感事项拦截 + 引用校验
  llm           模型层：可替换推理接口（Mock / OpenAI 兼容）
  tracer        治理层：全链路 trace
"""

__version__ = "1.0.0"
