"""Qdrant 后端接口兼容性回归测试（不需要安装 qdrant-client）。

背景：`QdrantClient.search()` 在 qdrant-client 1.13 起被弃用、1.16 起被移除，
而 requirements-optional 只写了 `qdrant-client>=1.10`。新环境里 `search()` 会
直接 AttributeError，档位 3（生产向量库）整条链路不可用。

这里用假客户端验证：新接口优先、旧接口回退，且调用参数正确。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.config import Settings
from app.index.store import VectorIndex


def _index_with_client(client) -> VectorIndex:
    vi = VectorIndex.__new__(VectorIndex)  # 跳过 __init__，避免真的去连 Qdrant
    vi.s = Settings(_env_file=None, qdrant_collection="hybridrag")
    vi.backend = "qdrant"
    vi.client = client
    vi.dim = 4
    vi.ids = []
    vi.matrix = np.zeros((0, 4), dtype=np.float32)
    return vi


def _points():
    return [
        SimpleNamespace(payload={"chunk_id": "cid_a"}, score=0.91),
        SimpleNamespace(payload={"chunk_id": "cid_b"}, score=0.42),
    ]


def test_prefers_query_points_when_available():
    calls: list[dict] = []

    class _Client:
        def query_points(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(points=_points())

        def search(self, **kwargs):  # 不应被调用
            raise AssertionError("新客户端必须走 query_points，而不是已移除的 search")

    hits = _index_with_client(_Client()).search(np.ones(4, dtype=np.float32), 2)

    assert hits == [("cid_a", 0.91), ("cid_b", 0.42)]
    assert calls[0]["collection_name"] == "hybridrag"
    assert calls[0]["limit"] == 2
    assert len(calls[0]["query"]) == 4


def test_falls_back_to_search_on_old_client():
    calls: list[dict] = []

    class _OldClient:
        def search(self, **kwargs):
            calls.append(kwargs)
            return _points()

    hits = _index_with_client(_OldClient()).search(np.ones(4, dtype=np.float32), 2)

    assert hits == [("cid_a", 0.91), ("cid_b", 0.42)]
    assert calls[0]["collection_name"] == "hybridrag"
    assert calls[0]["limit"] == 2
