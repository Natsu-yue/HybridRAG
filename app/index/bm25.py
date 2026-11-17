"""BM25 稀疏检索：中文分词 + 倒排打分，弥补纯向量检索对精确关键词/编号的盲区。

典型失效场景：用户问「ERR-4021 怎么处理」，向量模型会把这串编号平滑掉，
而 BM25 能靠字面精确命中。这正是混合检索存在的理由。
"""
from __future__ import annotations

import json
import re

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from ..config import Settings
from ..logger import get_logger
from ..schemas import Chunk

log = get_logger(__name__)

STOPWORDS = {"的", "了", "和", "是", "在", "有", "与", "及", "或", "一个", "这", "那", "吗", "呢", "请", "如何", "什么"}


def tokenize(text: str) -> list[str]:
    words = [
        w.strip()
        for w in jieba.lcut((text or "").lower())
        if w.strip() and not re.fullmatch(r"[\W_]+", w) and w.strip() not in STOPWORDS
    ]
    return words or ["<empty>"]


class BM25Index:
    def __init__(self, s: Settings):
        self.path = s.index_dir / "bm25.json"
        self.ids: list[str] = []
        self.model: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        self.ids = [c.chunk_id for c in chunks]
        # 标题路径重复拼入一次，相当于给标题词做轻度词频加权
        corpus = [tokenize(f"{c.heading_path} {c.heading_path} {c.text}") for c in chunks]
        self.model = BM25Okapi(corpus) if corpus else None
        self.path.write_text(
            json.dumps({"ids": self.ids, "corpus": corpus}, ensure_ascii=False), encoding="utf-8"
        )
        log.info("BM25 索引已重建 | docs=%s", len(self.ids))

    def load(self) -> bool:
        if not self.path.exists():
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.ids = data["ids"]
            corpus = data["corpus"]
            self.model = BM25Okapi(corpus) if corpus else None
            return True
        except Exception as exc:  # 索引损坏不应阻塞启动，重建即可
            log.warning("BM25 索引加载失败，将自动重建：%s", exc)
            return False

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self.model is None or not self.ids:
            return []
        scores = np.asarray(self.model.get_scores(tokenize(query)), dtype=np.float32)
        k = min(top_k, len(self.ids))
        if k <= 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.ids[int(i)], float(scores[int(i)])) for i in idx if scores[int(i)] > 0]
