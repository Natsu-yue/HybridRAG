"""持久化层：SQLite 存文档/chunk/会话/Trace，向量索引支持 memory 与 Qdrant 双后端。

memory 后端用 numpy 矩阵 + .npy 落盘，零外部依赖、便于 clone 即跑；
qdrant 后端用 HNSW + payload 过滤，面向更大规模语料。两者对上层接口完全一致。
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

from ..config import Settings
from ..logger import get_logger
from ..schemas import Chunk

log = get_logger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    source      TEXT NOT NULL,
    chunk_count INTEGER DEFAULT 0,
    updated_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    text         TEXT NOT NULL,
    source       TEXT NOT NULL,
    heading_path TEXT DEFAULT '',
    page         INTEGER,
    parent_id    TEXT,
    parent_text  TEXT,
    meta_json    TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id);
CREATE TABLE IF NOT EXISTS traces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT,
    payload     TEXT NOT NULL,
    created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class MetadataStore:
    def __init__(self, s: Settings):
        s.resolve(s.data_dir).mkdir(parents=True, exist_ok=True)
        self.path = s.db_path
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    # ---------- 文档与 chunk ----------
    def upsert_document(self, doc_id: str, filename: str, source: str, chunk_count: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO documents(doc_id, filename, source, chunk_count, updated_at) "
                "VALUES(?,?,?,?,CURRENT_TIMESTAMP) "
                "ON CONFLICT(doc_id) DO UPDATE SET filename=excluded.filename, "
                "source=excluded.source, chunk_count=excluded.chunk_count, "
                "updated_at=CURRENT_TIMESTAMP",
                (doc_id, filename, source, chunk_count),
            )

    def insert_chunks(self, chunks: Iterable[Chunk]) -> None:
        rows = [
            (
                c.chunk_id, c.doc_id, c.text, c.source, c.heading_path, c.page,
                c.parent_id, c.parent_text, json.dumps(c.meta, ensure_ascii=False),
            )
            for c in chunks
        ]
        if not rows:
            return
        with self._conn() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO chunks"
                "(chunk_id,doc_id,text,source,heading_path,page,parent_id,parent_text,meta_json)"
                " VALUES(?,?,?,?,?,?,?,?,?)",
                rows,
            )

    def delete_document(self, doc_id: str) -> list[str]:
        """返回被删除的 chunk_id，供向量/BM25 索引做增量清理。"""
        with self._conn() as conn:
            ids = [r[0] for r in conn.execute("SELECT chunk_id FROM chunks WHERE doc_id=?", (doc_id,))]
            conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
        return ids

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"],
            doc_id=row["doc_id"],
            text=row["text"],
            source=row["source"],
            heading_path=row["heading_path"] or "",
            page=row["page"],
            parent_id=row["parent_id"],
            parent_text=row["parent_text"],
            meta=json.loads(row["meta_json"] or "{}"),
        )

    def get_chunks(self, ids: Iterable[str]) -> dict[str, Chunk]:
        ids = list(dict.fromkeys(ids))
        if not ids:
            return {}
        out: dict[str, Chunk] = {}
        with self._conn() as conn:
            for start in range(0, len(ids), 400):
                batch = ids[start : start + 400]
                marks = ",".join("?" for _ in batch)
                for row in conn.execute(f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", batch):
                    out[row["chunk_id"]] = self._row_to_chunk(row)
        return out

    def all_chunks(self) -> list[Chunk]:
        with self._conn() as conn:
            return [self._row_to_chunk(r) for r in conn.execute("SELECT * FROM chunks")]

    def list_documents(self) -> list[dict]:
        with self._conn() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM documents ORDER BY updated_at DESC")]

    def counts(self) -> tuple[int, int]:
        with self._conn() as conn:
            d = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            c = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return int(d), int(c)

    # ---------- 会话 ----------
    def add_message(self, session_id: str, role: str, content: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO messages(session_id, role, content) VALUES(?,?,?)",
                (session_id, role, content),
            )

    def get_history(self, session_id: str, limit: int = 6) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id=? "
                "ORDER BY id DESC LIMIT ?", (session_id, limit)
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def clear_session(self, session_id: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))

    # ---------- Trace ----------
    def save_trace(self, session_id: str, payload: dict) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO traces(session_id, payload) VALUES(?,?)",
                (session_id, json.dumps(payload, ensure_ascii=False)),
            )


class VectorIndex:
    def __init__(self, s: Settings, dim: int):
        self.s = s
        self.dim = int(dim)
        self.backend = s.vector_backend
        self.dir: Path = s.index_dir
        self.ids: list[str] = []
        self.matrix = np.zeros((0, self.dim), dtype=np.float32)
        self.client = None
        if self.backend == "qdrant":
            self._init_qdrant()
        elif self.backend == "memory":
            self._load()
        else:
            raise ValueError(f"未知 VECTOR_BACKEND: {self.backend}")

    # ---------- memory ----------
    def _paths(self) -> tuple[Path, Path, Path]:
        return self.dir / "vectors.npy", self.dir / "vector_ids.json", self.dir / "vector_meta.json"

    def _load(self) -> None:
        vec_path, ids_path, meta_path = self._paths()
        if not (vec_path.exists() and ids_path.exists() and meta_path.exists()):
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("dim", -1)) != self.dim:
            raise ValueError(
                f"索引维度 {meta.get('dim')} 与当前 Embedding 维度 {self.dim} 不一致。"
                "切换 Embedding 模型后请执行 `python -m scripts.cli reset` 重新建库。"
            )
        self.matrix = np.load(str(vec_path)).astype(np.float32)
        self.ids = json.loads(ids_path.read_text(encoding="utf-8"))
        log.info("向量索引已加载 | backend=memory dim=%s vectors=%s", self.dim, len(self.ids))

    def _save(self) -> None:
        vec_path, ids_path, meta_path = self._paths()
        np.save(str(vec_path), self.matrix)
        ids_path.write_text(json.dumps(self.ids, ensure_ascii=False), encoding="utf-8")
        meta_path.write_text(json.dumps({"dim": self.dim, "count": len(self.ids)}), encoding="utf-8")

    # ---------- qdrant ----------
    def _init_qdrant(self) -> None:
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as exc:
            raise ImportError(
                "VECTOR_BACKEND=qdrant 需要 qdrant-client："
                "pip install -r requirements-optional.txt"
            ) from exc
        self.client = QdrantClient(url=self.s.qdrant_url, timeout=30)
        name = self.s.qdrant_collection
        existing = [c.name for c in self.client.get_collections().collections]
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        else:
            info = self.client.get_collection(name)
            size = info.config.params.vectors.size
            if size != self.dim:
                raise ValueError(
                    f"Qdrant collection 维度 {size} 与当前 {self.dim} 不一致，请删除 collection 后重建。"
                )
        log.info("向量索引已连接 | backend=qdrant collection=%s", name)

    # ---------- 统一接口 ----------
    def add(self, ids: list[str], vectors: np.ndarray, doc_ids: list[str] | None = None) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"向量维度错误：期望 (N,{self.dim})，实际 {vectors.shape}")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

        if self.backend == "qdrant":
            from qdrant_client.models import PointStruct

            doc_ids = doc_ids or [""] * len(ids)
            # chunk_id 是 16 位十六进制字符串，直接转成无符号整数作为 Qdrant point id
            points = [
                PointStruct(
                    id=int(cid, 16),
                    vector=vectors[i].tolist(),
                    payload={"doc_id": doc_ids[i], "chunk_id": cid},
                )
                for i, cid in enumerate(ids)
            ]
            self.client.upsert(collection_name=self.s.qdrant_collection, points=points)
        else:
            drop = set(ids)
            keep = [i for i, cid in enumerate(self.ids) if cid not in drop]
            self.ids = [self.ids[i] for i in keep] + list(ids)
            self.matrix = (
                np.vstack([self.matrix[keep], vectors]) if keep else vectors.copy()
            )
            self._save()

    def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        if self.backend == "qdrant":
            from qdrant_client.models import PointIdsList

            self.client.delete(
                collection_name=self.s.qdrant_collection,
                points_selector=PointIdsList(points=[int(cid, 16) for cid in ids]),
            )
        else:
            drop = set(ids)
            keep = [i for i, cid in enumerate(self.ids) if cid not in drop]
            if len(keep) == len(self.ids):
                return
            self.ids = [self.ids[i] for i in keep]
            self.matrix = self.matrix[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
            self._save()

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if self.backend == "qdrant":
            points = self._qdrant_search(q.tolist(), top_k)
            return [(p.payload.get("chunk_id", ""), float(p.score)) for p in points]

        if self.matrix.shape[0] == 0:
            return []
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q /= norm
        scores = self.matrix @ q
        k = min(top_k, len(self.ids))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.ids[int(i)], float(scores[int(i)])) for i in idx]

    def _qdrant_search(self, vector: list[float], top_k: int) -> list:
        """兼容不同版本的 qdrant-client。

        `search()` 从 1.13 起被标记弃用、1.16 起被移除，替代品是 `query_points()`。
        这里优先走新接口，旧客户端再回退，避免 requirements-optional 里的
        `qdrant-client>=1.10` 在新环境直接 AttributeError。
        """
        if hasattr(self.client, "query_points"):
            result = self.client.query_points(
                collection_name=self.s.qdrant_collection, query=vector, limit=top_k
            )
            return list(result.points)
        return list(
            self.client.search(
                collection_name=self.s.qdrant_collection, query_vector=vector, limit=top_k
            )
        )

    @property
    def count(self) -> int:
        if self.backend == "qdrant":
            return int(self.client.count(self.s.qdrant_collection, exact=True).count)
        return len(self.ids)
