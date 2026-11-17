"""答案生成：非流式 / SSE 流式、引用绑定、拒答、全链路 Trace、离线抽取式降级。"""
from __future__ import annotations

import math
import re
import time
from typing import Iterator

from ..config import Settings
from ..index.bm25 import tokenize
from ..index.store import MetadataStore
from ..logger import get_logger
from ..providers import Providers
from ..retrieval.pipeline import Retriever
from ..schemas import Citation, Trace
from .prompt import (
    ABSTAIN_ANSWER,
    build_context,
    build_messages,
)

log = get_logger(__name__)


def extractive_answer(question: str, hits: list, citations: list[Citation]) -> str:
    """离线演示模式：不调用任何大模型，做带引用的抽取式回答。

    刻意保持朴素——它只用于证明「检索 -> 组装 -> 生成 -> 引用」链路是通的。
    任何对外展示的评测指标都必须在真实 Embedding + LLM 下重新跑出来。
    """
    if not hits:
        return ABSTAIN_ANSWER
    q_tokens = set(tokenize(question))
    # 含数字或英文的 token（错误码、参数名、金额）是强区分特征，给额外权重
    proper = {
        t for t in q_tokens
        if re.search(r"\d", t) or (len(t) >= 3 and re.search(r"[a-zA-Z]", t))
    }
    # 只在前两条命中里选句，并给靠前的命中加权，避免跨文档混入无关内容
    candidates: list[tuple[float, int, int, str]] = []
    for index, hit in enumerate(hits[:2], start=1):
        for pos, raw in enumerate(re.split(r"[。！？\n；;|]", hit.chunk.text)):
            sent = raw.strip()[:180]
            if len(sent) < 12:  # 过滤标题行与表格单元格这类无信息量碎片
                continue
            s_tokens = set(tokenize(sent))
            common = q_tokens & s_tokens
            spec = sum(2.5 for t in common if t in proper)
            # sqrt(句长) 归一，避免短句因分母小被过度放大
            base = len(common) / math.sqrt(len(s_tokens)) + spec if common else 0.0
            candidates.append((base / math.sqrt(index), index, pos, sent))

    ranked = sorted(candidates, key=lambda c: -c[0])
    picked = [c for c in ranked[:2] if c[0] >= 0.15]
    # 无论打分如何，始终保留 Top-1 命中的首个有效句子：
    # 离线档位没有语义能力，用「原文首句」兜底比用打分硬凑更可靠。
    first = min((c for c in candidates if c[1] == 1), key=lambda c: c[2], default=None)
    if first and first not in picked:
        picked.append(first)
    if not picked and candidates:
        picked = [first or candidates[0]]
    if not picked:
        picked = [(0.0, 1, 0, hits[0].chunk.text.strip()[:160])]
    picked.sort(key=lambda c: (c[1], c[2]))
    body = "\n".join(f"- {sent} [{idx}]" for _, idx, _, sent in picked[:3])
    return f"离线演示（未接入大模型），以下为检索命中的原文片段：\n{body}"


def _chunk_text(text: str, size: int = 12) -> Iterator[str]:
    for i in range(0, len(text), size):
        yield text[i : i + size]


class AnswerEngine:
    def __init__(
        self,
        s: Settings,
        providers: Providers,
        retriever: Retriever | None = None,
        store: MetadataStore | None = None,
    ):
        self.s = s
        self.providers = providers
        self.retriever = retriever or Retriever(s, providers)
        self.store = store or self.retriever.store

    # ---------- 公共准备阶段 ----------
    def prepare(self, question: str, history: list[dict] | None, top_k: int | None):
        started = time.perf_counter()
        result = self.retriever.retrieve(question, history=history, top_k=top_k)
        context, citations, _ = build_context(result.hits, self.s)
        messages = build_messages(question, context, history)

        abstained = result.abstained and self.s.enable_abstain
        trace = Trace(
            question=question,
            rewritten_queries=result.rewritten_queries,
            hits=[h.as_dict() for h in result.hits],
            stages_ms=dict(result.stages_ms),
            mode=self.providers.llm.name,
            abstained=abstained,
        )
        trace.stages_ms["retrieve_ms"] = round((time.perf_counter() - started) * 1000, 3)
        trace.prompt_tokens = sum(len(m["content"]) for m in messages) // 2  # 粗略估算
        return result, context, citations, messages, trace, abstained

    # ---------- 非流式 ----------
    def answer(self, question: str, history: list[dict] | None = None, top_k: int | None = None) -> dict:
        started = time.perf_counter()
        result, _, citations, messages, trace, abstained = self.prepare(question, history, top_k)

        if abstained:
            text = ABSTAIN_ANSWER
        elif self.providers.llm.name == "mock":
            text = extractive_answer(question, result.hits, citations)
        else:
            try:
                text = self.providers.llm.complete(
                    messages,
                    temperature=self.s.llm_temperature,
                    max_tokens=self.s.llm_max_tokens,
                )
            except Exception as exc:
                log.error("LLM 调用失败：%s", exc)
                text = f"模型服务调用失败：{exc}。检索结果已保留在右侧检索详情中。"

        trace.completion_tokens = len(text) // 2
        trace.total_ms = round((time.perf_counter() - started) * 1000, 3)
        return {"answer": text, "citations": citations, "trace": trace.as_dict()}

    # ---------- SSE 流式事件 ----------
    def stream_events(
        self, question: str, history: list[dict] | None = None, top_k: int | None = None
    ) -> Iterator[dict]:
        started = time.perf_counter()
        result, _, citations, messages, trace, abstained = self.prepare(question, history, top_k)
        yield {"event": "trace", "data": trace.as_dict()}

        pieces: list[str] = []
        if abstained:
            for piece in _chunk_text(ABSTAIN_ANSWER):
                pieces.append(piece)
                yield {"event": "delta", "data": {"text": piece}}
        elif self.providers.llm.name == "mock":
            for piece in _chunk_text(extractive_answer(question, result.hits, citations)):
                pieces.append(piece)
                yield {"event": "delta", "data": {"text": piece}}
        else:
            try:
                for piece in self.providers.llm.stream(
                    messages,
                    temperature=self.s.llm_temperature,
                    max_tokens=self.s.llm_max_tokens,
                ):
                    pieces.append(piece)
                    yield {"event": "delta", "data": {"text": piece}}
            except Exception as exc:
                log.error("LLM 流式调用失败：%s", exc)
                msg = f"\n[模型服务异常：{exc}]"
                pieces.append(msg)
                yield {"event": "delta", "data": {"text": msg}}

        answer = "".join(pieces)
        trace.completion_tokens = len(answer) // 2
        trace.total_ms = round((time.perf_counter() - started) * 1000, 3)
        yield {
            "event": "done",
            "data": {
                "answer": answer,
                "citations": [c.model_dump() for c in citations],
                "trace": trace.as_dict(),
            },
        }
