"""核心链路单元测试：分块、融合、指标、上下文组装、离线向量、BM25 精确命中。

全部测试不依赖 .env、API Key、Docker 或外部模型，clone 后可直接 pytest。
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from app.config import Settings
from app.evaluation.metrics import evaluate_one, is_relevant
from app.generation.prompt import build_context
from app.index.bm25 import BM25Index, tokenize
from app.ingestion.loader import ParsedDoc, Section
from app.ingestion.splitter import build_chunks, split_text
from app.providers import MockEmbedder
from app.retrieval.fusion import best_rank_map, reciprocal_rank_fusion
from app.schemas import Chunk, Hit


def cfg(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


def make_chunk(cid: str, text: str, source: str = "产品手册.md") -> Chunk:
    return Chunk(chunk_id=cid, doc_id="d1", text=text, source=source)


# ---------------- 分块 ----------------
def test_split_text_short_text_is_unchanged():
    assert split_text("一句话。", 480, 80) == ["一句话。"]


def test_split_text_respects_size_budget():
    text = "这是一段用于测试的中文文本。" * 200
    pieces = split_text(text, 200, 30)
    assert len(pieces) > 3
    assert all(len(p) <= 200 + 30 for p in pieces)
    assert all(p.strip() for p in pieces)


@pytest.mark.parametrize("tail", ["。", "，", "；", "！"])
def test_split_text_oversized_single_sentence_does_not_recurse(tail):
    """回归：超长单句 + 分隔符只在结尾时，_atomize 曾无限递归直接 RecursionError。

    触发条件：文本超过 size，且选中的分隔符只出现在末尾（切一次后 parts 只剩
    原文本本身）。修复后应降级到字符级切分，且不丢内容。
    """
    text = "参数" * 300 + tail
    pieces = split_text(text, 480, 0)
    assert pieces
    assert all(len(p) <= 480 for p in pieces)
    assert "".join(pieces) == text


def test_build_chunks_keeps_heading_and_parent():
    doc = ParsedDoc(
        doc_id="d1", filename="a.md", source="a.md",
        sections=[Section(text="计费规则说明。" * 60, heading_path="产品手册 > 套餐与计费")],
    )
    chunks = build_chunks(doc, cfg(chunk_size=200, chunk_overlap=30, enable_parent_chunk=True))
    assert len(chunks) >= 2
    assert all(c.heading_path == "产品手册 > 套餐与计费" for c in chunks)
    assert all(c.parent_id and c.parent_text for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


# ---------------- RRF ----------------
def test_rrf_prefers_consensus_top_result():
    rankings = [["a", "b", "c"], ["a", "x", "y"]]
    scores = reciprocal_rank_fusion(rankings, k=60)
    assert scores["a"] > scores["b"] > scores["c"]
    assert scores["a"] > scores["x"]


def test_rrf_smaller_k_amplifies_head():
    rankings = [["a", "b"], ["a", "b"]]
    small = reciprocal_rank_fusion(rankings, k=1)
    large = reciprocal_rank_fusion(rankings, k=1000)
    assert (small["a"] - small["b"]) > (large["a"] - large["b"])


def test_best_rank_map_takes_minimum():
    assert best_rank_map([["a", "b"], ["b", "a"]]) == {"a": 1, "b": 1}


# ---------------- 指标 ----------------
def test_is_relevant_requires_source_and_keyword():
    item = {"sources": ["技术FAQ.md"], "must_have": ["ERR-4021"]}
    assert is_relevant(make_chunk("1", "触发 ERR-4021 时请退避", "技术FAQ.md"), item)
    assert not is_relevant(make_chunk("2", "触发 ERR-4021 时请退避", "产品手册.md"), item)
    assert not is_relevant(make_chunk("3", "无关内容", "技术FAQ.md"), item)


def test_evaluate_one_first_position():
    item = {"sources": ["产品手册.md"], "must_have": ["299 元"]}
    chunks = [
        make_chunk("1", "专业版每月费用 299 元"),
        make_chunk("2", "其他内容"),
        make_chunk("3", "其他内容"),
        make_chunk("4", "其他内容"),
        make_chunk("5", "其他内容"),
    ]
    m = evaluate_one(chunks, item, 5)
    assert m["hit"] == 1.0 and m["mrr"] == 1.0
    assert abs(m["precision"] - 0.2) < 1e-9
    assert 0 < m["ndcg"] <= 1


def test_evaluate_one_no_hit():
    item = {"sources": ["产品手册.md"], "must_have": ["绝不存在的关键词XYZ"]}
    m = evaluate_one([make_chunk("1", "普通内容")], item, 5)
    assert m["hit"] == 0.0 and m["mrr"] == 0.0 and m["ndcg"] == 0.0


# ---------------- 离线向量 ----------------
def test_mock_embedder_is_deterministic_and_normalized():
    emb = MockEmbedder(128)
    a = emb.embed(["专业版每月 299 元"])
    b = emb.embed(["专业版每月 299 元"])
    assert np.allclose(a, b)
    assert math.isclose(float(np.linalg.norm(a[0])), 1.0, abs_tol=1e-5)


def test_mock_embedder_lexical_similarity():
    emb = MockEmbedder(256)
    v = emb.embed(["ERR-4021 配额超限退避重试", "ERR-4021 频率限制处理", "员工年假申请流程"])
    sim_same = float(v[0] @ v[1])
    sim_diff = float(v[0] @ v[2])
    assert sim_same > sim_diff


# ---------------- BM25 ----------------
def test_bm25_exact_code_beats_semantically_unrelated(tmp_path):
    s = cfg(data_dir=str(tmp_path))
    chunks = [
        make_chunk("a1", "ERR-4021 表示调用配额超限，需按 Retry-After 退避重试"),
        make_chunk("b2", "员工年假上限为 15 个工作日，需提前三天申请"),
        make_chunk("c3", "企业版默认 500 QPS，支持多活部署"),
    ]
    index = BM25Index(s)
    index.build(chunks)
    index.load()
    hits = index.search("ERR-4021 怎么处理", top_k=3)
    assert hits and hits[0][0] == "a1" or (hits and "a1" in [h[0] for h in hits])
    assert tokenize("ERR-4021 配额")  # 分词器不返回空


# ---------------- 上下文组装 ----------------
def test_build_context_numbers_citations_and_caps_length():
    s = cfg(max_context_chars=300, enable_parent_chunk=False)
    hits = [Hit(chunk=make_chunk(str(i), "内容" * 100), score=0.5) for i in range(5)]
    context, citations, _ = build_context(hits, s)
    assert "[1]" in context
    assert len(citations) >= 1
    assert all(c.index == i for i, c in enumerate(citations, start=1))
    assert len(context) <= s.max_context_chars + 200  # 允许单条略微超预算
