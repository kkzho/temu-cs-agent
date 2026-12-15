"""治理层：全链路 trace。

每一轮对话生成一条结构化 trace：情绪分、路由、工具调用、检索命中、
护栏结果、最终动作——任何一条回答都可以回放它当时的依据。
落盘为 JSON Lines（traces/traces.jsonl），生产环境对接可观测平台。
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from . import config


class Tracer:
    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.records: list[dict] = []

    def log(self, stage: str, **data) -> dict:
        rec = {"ts": round(time.time(), 3), "session": self.session_id,
               "stage": stage, **data}
        self.records.append(rec)
        return rec

    def turn_trace(self, **summary) -> dict:
        """汇总一轮的完整 trace（供回放与评测使用）。"""
        rec = {"session": self.session_id, "turn_summary": summary,
               "stages": self.records}
        self.records = []
        return rec

    def save(self, trace: dict) -> Path:
        config.TRACE_DIR.mkdir(exist_ok=True)
        path = config.TRACE_DIR / "traces.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
        return path

    @staticmethod
    def format_turn(trace: dict) -> str:
        """人类可读的回放格式。"""
        lines = []
        s = trace.get("turn_summary", {})
        lines.append(f"── turn [{s.get('action')}] emotion={s.get('emotion_score')} "
                     f"route={s.get('route')} ──")
        for st in trace.get("stages", []):
            detail = {k: v for k, v in st.items()
                      if k not in ("ts", "session", "stage")}
            lines.append(f"  · {st['stage']}: {json.dumps(detail, ensure_ascii=False)}")
        return "\n".join(lines)
