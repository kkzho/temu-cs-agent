"""RAG 能力层：政策知识检索。

流水线：加载 → 向量化（字符二元组，零依赖实现）→ 召回（求不漏）
→ 重排（求排准）→ 阈值兜底（低于阈值不自动回答）。

生产替换点：embed 换预训练语义模型（bge 等）、暴力遍历换 Faiss/Milvus；
流水线结构不变。阈值在评测集上校准（见 evals/run_eval.py）。
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from . import config


def tokenize(text: str) -> list[str]:
    text = re.sub(r"\s+", "", text.lower())
    return [text[i:i + 2] for i in range(len(text) - 1)] or [text]


def embed(text: str) -> Counter:
    return Counter(tokenize(text))


def cosine(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[t] * b[t] for t in common)
    n1 = math.sqrt(sum(x * x for x in a.values()))
    n2 = math.sqrt(sum(x * x for x in b.values()))
    return dot / (n1 * n2) if n1 and n2 else 0.0


@dataclass
class RetrievedChunk:
    score: float          # 重排后得分
    recall_score: float   # 召回阶段向量得分
    entry: dict           # 知识条目（含 id，用于引用）


class KnowledgeBase:
    def __init__(self, path=None):
        path = path or config.KNOWLEDGE_FILE
        with open(path, encoding="utf-8") as f:
            self.entries = json.load(f)
        # 离线建索引：标题 + 关键词扩展并入向量。
        # 关键词扩展解决"查询词与文档词汇不对齐"（如用户问'能退吗'，
        # 文档写'支持无理由退货'）——这是召回率性价比最高的一步。
        self._index = [(e, embed(e["title"] + e["text"] + " "
                                 + " ".join(e.get("keywords", []))))
                       for e in self.entries]

    def get(self, entry_id: str) -> dict | None:
        return next((e for e in self.entries if e["id"] == entry_id), None)

    def retrieve(self, query: str, category: str | None = None,
                 k: int = None, keep: int = None,
                 threshold: float = None) -> list[RetrievedChunk]:
        k = k or config.RAG_TOP_K
        keep = keep or config.RAG_KEEP
        threshold = config.RAG_THRESHOLD if threshold is None else threshold

        # ① 召回：向量相似度 Top-K
        qv = embed(query)
        scored = [(cosine(qv, vec), e) for e, vec in self._index]
        scored.sort(key=lambda x: -x[0])
        candidates = scored[:k]

        # ② 重排：向量分 + 查询词命中率 + 品类相关性加成
        q_tokens = set(tokenize(query))
        ranked = []
        for vec_score, entry in candidates:
            overlap = len(q_tokens & set(tokenize(entry["text"]))) / max(len(q_tokens), 1)
            score = 0.6 * vec_score + 0.4 * overlap
            if category and (category in entry.get("applies_to", [])
                             or "all" in entry.get("applies_to", [])):
                score += 0.02  # 品类匹配小幅加成，不改变主排序逻辑
            ranked.append(RetrievedChunk(score=score, recall_score=vec_score, entry=entry))
        ranked.sort(key=lambda c: -c.score)

        # ③ 阈值兜底：低于阈值 → 返回空，编排层转人工（宁可不答，不可编造）
        return [c for c in ranked[:keep] if c.score >= threshold]
