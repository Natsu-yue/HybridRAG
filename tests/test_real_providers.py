"""真实模型档位的协议层测试：不需要 API Key、不发起真实网络请求。

用 fake client / MockTransport 验证 OpenAI 兼容协议解析、密钥回退、
维度校验，以及按档位生成的报告声明。
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
import pytest

from app.config import Settings
from app.evaluation.report import render_abstain_report, runtime_disclaimer
from app.providers import (
    MockEmbedder,
    NoopReranker,
    NullLLM,
    OpenAICompatEmbedder,
    OpenAICompatReranker,
    Providers,
    FastReranker,
)


def cfg(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


# ---------------- 密钥回退 ----------------
def test_single_key_reused_by_all_three_providers():
    s = cfg(llm_api_key="KEY-A", embed_api_key="", rerank_api_key="")
    assert s.effective_llm_api_key == "KEY-A"
    assert s.effective_embed_api_key == "KEY-A"
    assert s.effective_rerank_api_key == "KEY-A"


def test_explicit_keys_are_not_overridden():
    s = cfg(llm_api_key="A", embed_api_key="B", rerank_api_key="C")
    assert (s.effective_llm_api_key, s.effective_embed_api_key,
            s.effective_rerank_api_key) == ("A", "B", "C")


def test_missing_key_raises_clear_error():
    s = cfg(embed_provider="openai_compat")
    with pytest.raises(ValueError, match="EMBED_API_KEY"):
        OpenAICompatEmbedder(s)


# ---------------- OpenAI 兼容 Embedding ----------------
class _FakeEmbeddings:
    def create(self, model, input):
        items = [
            SimpleNamespace(index=i, embedding=[float(i + 1), 1.0, 0.0, 0.0])
            for i in range(len(input))
        ]
        items.reverse()  # 故意乱序，验证按 index 还原顺序
        return SimpleNamespace(data=items)


class _FakeOpenAI:
    def __init__(self, **kwargs):
        self.embeddings = _FakeEmbeddings()
        self.kwargs = kwargs


def test_openai_compat_embedder_batches_sorts_and_normalizes():
    s = cfg(embed_provider="openai_compat", embed_api_key="K",
            embed_dim=4, embed_batch_size=2)
    with patch("app.providers.OpenAI", _FakeOpenAI):
        out = OpenAICompatEmbedder(s).embed(["a", "b", "c"])
    assert out.shape == (3, 4)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)


def test_openai_compat_embedder_rejects_wrong_dimension():
    s = cfg(embed_provider="openai_compat", embed_api_key="K",
            embed_dim=8, embed_batch_size=2)
    with patch("app.providers.OpenAI", _FakeOpenAI):
        with pytest.raises(ValueError, match="不一致"):
            OpenAICompatEmbedder(s).embed(["a", "b"])


def test_openai_compat_embedder_uses_fallback_key():
    s = cfg(embed_provider="openai_compat", llm_api_key="FALLBACK",
            embed_dim=4, embed_batch_size=2)
    with patch("app.providers.OpenAI", return_value=_FakeOpenAI()) as fake_ctor:
        OpenAICompatEmbedder(s)
    assert fake_ctor.call_args.kwargs["api_key"] == "FALLBACK"


# ---------------- OpenAI 兼容 Rerank ----------------
def test_rerank_parses_results_and_ignores_out_of_range_index():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/rerank")
        assert json.loads(request.content)["documents"] == ["a", "b", "c"]
        return httpx.Response(200, json={"results": [
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "score": 0.1},
            {"index": 99, "relevance_score": 1.0},
        ]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    s = cfg(rerank_provider="openai_compat", rerank_api_key="K",
            rerank_base_url="https://example.test/v1")
    with patch("app.providers.httpx.Client", return_value=client):
        scores = OpenAICompatReranker(s).rerank("q", ["a", "b", "c"])
    assert scores == [0.1, 0.0, 0.9]


def test_rerank_accepts_data_envelope():
    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 1, "relevance_score": 0.7}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    s = cfg(rerank_provider="openai_compat", rerank_api_key="K")
    with patch("app.providers.httpx.Client", return_value=client):
        assert OpenAICompatReranker(s).rerank("q", ["a", "b"]) == [0.0, 0.7]


# ---------------- 报告声明按档位区分 ----------------
class _RealEmbedder:
    name = "local"
    dim = 512

    def embed(self, texts):
        return np.zeros((len(texts), self.dim), dtype=np.float32)


def test_disclaimer_flags_mock_embedding():
    text = runtime_disclaimer(Providers(MockEmbedder(8), NullLLM(), None))
    assert "词面哈希" in text
    assert "不构成语义检索效果" in text


def test_disclaimer_allows_real_retrieval_metrics_but_flags_mock_llm():
    text = runtime_disclaimer(Providers(_RealEmbedder(), NullLLM(), NoopReranker()))
    assert "真实语义向量" in text
    assert "检索指标" in text
    assert "需在真实 LLM 档位下复现" in text
    assert "重排步骤未生效" in text


# ---------------- 轻量本地 ONNX Embedding ----------------
def test_fastembedder_uses_query_prefix_and_normalizes(monkeypatch, tmp_path):
    import app.providers as providers

    class _FakeModel:
        def embed(self, texts):
            for _ in texts:
                yield np.ones(4, dtype=np.float32)

        def query_embed(self, texts):
            for _ in texts:
                yield np.array([3.0, 0.0, 0.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(providers, "_use_hf_mirror", lambda s: None)
    monkeypatch.setitem(
        sys.modules, "fastembed",
        SimpleNamespace(TextEmbedding=lambda **kw: _FakeModel()),
    )
    s = cfg(embed_provider="fastembed", embed_dim=4, data_dir=str(tmp_path))
    emb = providers.FastEmbedder(s)
    assert emb.name == "fastembed" and emb.dim == 4
    assert np.allclose(emb.embed(["a"]), np.full((1, 4), 0.5))
    assert np.allclose(emb.embed_query(["a"]), np.array([[1.0, 0.0, 0.0, 0.0]]))
    assert emb.embed([]).shape == (0, 4)


# ---------------- 轻量本地 ONNX Rerank ----------------
def test_fastreranker_returns_scores_in_input_order(monkeypatch, tmp_path):
    """rerank 必须按输入顺序返回分数，才能与 candidate_ids 正确 zip。"""
    import app.providers as providers

    class _FakeCrossEncoder:
        def rerank(self, query, documents, **kw):
            # 故意返回与文档内容相关的分数，验证顺序不被内部重排
            assert query == "测试查询"
            docs = list(documents)
            assert docs == ["文档甲", "文档乙", "文档丙"]
            yield 0.1
            yield 0.9
            yield 0.5

    fake_module = SimpleNamespace(
        TextCrossEncoder=lambda **kw: _FakeCrossEncoder()
    )
    monkeypatch.setattr(providers, "_use_hf_mirror", lambda s: None)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", fake_module)

    s = cfg(rerank_provider="fastembed", rerank_model="BAAI/bge-reranker-base", data_dir=str(tmp_path))
    rr = providers.FastReranker(s)
    scores = rr.rerank("测试查询", ["文档甲", "文档乙", "文档丙"])
    assert scores == [0.1, 0.9, 0.5]
    assert all(isinstance(x, float) for x in scores)
    assert rr.rerank("x", []) == []


def test_build_providers_selects_fastreranker(monkeypatch, tmp_path):
    """rerank_provider=fastembed 必须选中 FastReranker（而非 local/openai_compat）。"""
    import app.providers as providers

    class _FakeCrossEncoder:
        def rerank(self, query, documents, **kw):
            yield from (0.3 for _ in documents)

    monkeypatch.setattr(providers, "_use_hf_mirror", lambda s: None)
    monkeypatch.setitem(
        sys.modules, "fastembed.rerank.cross_encoder",
        SimpleNamespace(TextCrossEncoder=lambda **kw: _FakeCrossEncoder()),
    )
    s = cfg(
        embed_provider="mock", rerank_provider="fastembed",
        use_rerank=True, rerank_model="BAAI/bge-reranker-base", data_dir=str(tmp_path),
    )
    p = providers.build_providers(s)
    assert isinstance(p.reranker, providers.FastReranker)
    assert p.reranker.name == "fastembed"
    assert p.summary().find("rerank=fastembed") >= 0
    assert p.reranker.rerank("q", ["a", "b"]) == [0.3, 0.3]


def test_disclaimer_marks_fastembed_rerank_as_active():
    """真实本地重排生效后，报告不应再把 D/E 组标为「降级」。"""
    class _RealReranker:
        name = "fastembed"

        def rerank(self, query, texts):
            return [0.5] * len(texts)

    text = runtime_disclaimer(
        Providers(_RealEmbedder(), NullLLM(), _RealReranker())
    )
    assert "重排步骤已生效" in text
    assert "未配置" not in text


def test_abstain_report_threshold_zero_with_real_llm_does_not_claim_zero():
    """阈值为 0 但 LLM 真实时，不应写死「准确率为 0 是配置所致」。"""
    class _RealLLM:
        name = "openai_compat"

    class _RealEmbed:
        name = "openai_compat"
        dim = 1024

    result = {
        "accuracy": 1.0,
        "details": [{"question": "无依据问题？", "abstained": True, "reason": "无依据"}],
    }
    text = render_abstain_report(
        result, cfg(min_relevance_score=0.0),
        Providers(_RealEmbed(), _RealLLM(), NoopReranker()),
    )
    assert "拒答准确率：1.0000" in text
    assert "结果来自 LLM 拒答判断" in text
    assert "准确率为 0 是配置所致" not in text


def test_abstain_report_threshold_zero_with_mock_llm_keeps_warning():
    """阈值 0 且 mock LLM 时保留「不构成能力结论」警告。"""
    result = {
        "accuracy": 0.0,
        "details": [{"question": "无依据问题？", "abstained": False, "reason": "无依据"}],
    }
    text = render_abstain_report(
        result, cfg(min_relevance_score=0.0),
        Providers(MockEmbedder(8), NullLLM(), NoopReranker()),
    )
    assert "本次结果不构成能力结论" in text
