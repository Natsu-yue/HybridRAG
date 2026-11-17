"""建库编排：解析 -> 切分 -> 向量化 -> 写三处存储（SQLite / 向量 / BM25）。

增量策略：doc_id 由文件名稳定生成，重新上传同名文档时先删除该文档的旧 chunk
及对应向量，再写入新数据；其余文档不受影响，无需全库重建。
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

from ..config import Settings
from ..index.bm25 import BM25Index
from ..index.store import MetadataStore, VectorIndex
from ..logger import get_logger
from ..providers import Providers
from ..schemas import Chunk
from .loader import iter_files, load_file
from .splitter import build_chunks

log = get_logger(__name__)


def embed_text(chunk: Chunk) -> str:
    """标题路径参与向量化，提升「某某章节讲了什么」这类问题的召回。"""
    return f"{chunk.heading_path}\n{chunk.text}" if chunk.heading_path else chunk.text


class IngestPipeline:
    def __init__(self, s: Settings, providers: Providers):
        self.s = s
        self.providers = providers
        self.store = MetadataStore(s)
        self.vectors = VectorIndex(s, providers.embedder.dim)
        self.bm25 = BM25Index(s)

    def ingest_file(self, path: Path) -> int:
        doc = load_file(path)
        chunks = build_chunks(doc, self.s)
        if not chunks:
            log.warning("跳过空文档：%s", path.name)
            return 0

        old_ids = self.store.delete_document(doc.doc_id)
        self.vectors.delete(old_ids)

        self.store.upsert_document(doc.doc_id, doc.filename, doc.source, len(chunks))
        self.store.insert_chunks(chunks)
        vectors = self.providers.embedder.embed([embed_text(c) for c in chunks])
        self.vectors.add(
            [c.chunk_id for c in chunks], vectors, [c.doc_id for c in chunks]
        )
        log.info("已建库 | %s | chunks=%s", path.name, len(chunks))
        return len(chunks)

    def ingest_path(self, root: Path) -> tuple[int, int, float]:
        started = time.perf_counter()
        files = iter_files(root)
        if not files:
            log.warning("未在 %s 找到可解析文档", root)
            return 0, 0, 0.0
        total = 0
        for path in files:
            try:
                total += self.ingest_file(path)
            except Exception as exc:
                log.error("解析失败 %s：%s", path.name, exc)
                raise
        # 演示级实现：BM25 全量重建。语料 < 10 万 chunk 时开销可忽略，
        # 若需真正增量，替换为支持删除的倒排引擎（Elasticsearch / Qdrant sparse）。
        self.bm25.build(self.store.all_chunks())
        elapsed = (time.perf_counter() - started) * 1000
        return len(files), total, elapsed

    def clear_all(self) -> None:
        """清空本地索引与元数据（.env 与源码不受影响）。"""
        for name in ("vectors.npy", "vector_ids.json", "vector_meta.json", "bm25.json"):
            p = self.s.index_dir / name
            if p.exists():
                p.unlink()
        with self.store._conn() as conn:
            conn.executescript(
                "DELETE FROM chunks; DELETE FROM documents; DELETE FROM messages; DELETE FROM traces;"
            )
        if self.vectors.backend == "qdrant" and self.vectors.client:
            try:
                self.vectors.client.delete_collection(self.s.qdrant_collection)
            except Exception as exc:
                log.warning("删除 Qdrant collection 失败（可忽略）：%s", exc)
        data_dir = self.s.resolve(self.s.data_dir)
        for sub in ("uploads",):
            p = data_dir / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        log.info("本地索引已清空")
