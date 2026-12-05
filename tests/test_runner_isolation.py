"""评测器的单样本容错：一条样本失败不应让整轮实验归零。

背景：全量评测要跑 400+ 次检索调用，中途任何一次瞬时失败都会让已经跑完的组
白费。现在失败样本被单独记录（id + 异常），指标按成功样本统计，报告里标注
「部分失败（n 条）」并把失败样本列出来。
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import Settings
from app.evaluation import runner
from app.evaluation.report import render_ablation_report
from app.providers import MockEmbedder, NullLLM
from app.schemas import Chunk, Hit


class _FakeRetriever:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def retrieve(self, question, top_k=None):
        if question == "boom":
            raise RuntimeError("HTTP 400: The parameter is invalid")
        chunk = Chunk("c1", "d1", "专业版每月 299 元，按年付费享 8.5 折", "产品手册.md")
        return SimpleNamespace(
            hits=[Hit(chunk=chunk, score=1.0)],
            stages_ms={"total_ms": 1.0},
        )


def _settings(tmp_path) -> Settings:
    return Settings(_env_file=None, data_dir=str(tmp_path), embed_dim=8)


def test_failed_sample_is_skipped_and_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "Retriever", _FakeRetriever)
    s = _settings(tmp_path)
    providers = SimpleNamespace(reranker=None, embedder=MockEmbedder(8), llm=NullLLM())
    items = [
        {"id": "ok", "question": "专业版多少钱", "type": "exact",
         "sources": ["产品手册.md"], "must_have": ["299 元"]},
        {"id": "bad", "question": "boom", "type": "exact",
         "sources": ["产品手册.md"], "must_have": ["299 元"]},
    ]

    result = runner._run_group(
        "T_group", "test", {}, s, providers, None, None, None, items, False
    )

    assert result["failed"] == 1
    assert [e["id"] for e in result["errors"]] == ["bad"]
    assert result["metrics"]["count"] == 1, "指标分母应只统计成功样本"
    assert result["metrics"]["hit@5"] == 1.0
    assert result["status"] == "partial"

    text = render_ablation_report("ablation", [result], s, providers, 2, 1, 1, False)
    assert "部分失败" in text
    assert "bad" in text


def test_all_samples_failing_does_not_crash(monkeypatch, tmp_path):
    """极端情况：整组全失败也应产出可读报告，而不是抛异常。"""
    monkeypatch.setattr(runner, "Retriever", _FakeRetriever)
    s = _settings(tmp_path)
    providers = SimpleNamespace(reranker=None, embedder=MockEmbedder(8), llm=NullLLM())
    items = [{"id": "bad1", "question": "boom", "type": "exact"},
             {"id": "bad2", "question": "boom", "type": "exact"}]

    result = runner._run_group(
        "T_group", "test", {}, s, providers, None, None, None, items, False
    )

    assert result["failed"] == 2
    assert result["metrics"] == {}
    text = render_ablation_report("ablation", [result], s, providers, 2, 0, 0, False)
    assert "部分失败（2 条）" in text
