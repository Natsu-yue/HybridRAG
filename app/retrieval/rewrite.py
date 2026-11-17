"""查询改写：多轮指代消解 + Multi-Query 扩写。

两类常见问题：
  1) 「它多少钱？」—— 脱离上下文无法检索，需要补全为独立查询
  2) 「怎么配置超时？」—— 单一表述可能错过「超时时间设置」这类同义措辞，
     生成多个检索视角再用 RRF 合并，可显著提升召回率

无 LLM 时自动降级为纯规则实现，保证离线模式链路完整。
"""
from __future__ import annotations

import re

from ..config import Settings
from ..logger import get_logger
from ..providers import LLM

log = get_logger(__name__)

PRONOUNS = ("它", "这个", "那个", "上述", "前者", "后者", "其", "这个方案", "该")

REWRITE_PROMPT = """你是一个检索查询改写器。把用户问题改写成 {n} 个相互独立、可直接用于检索的完整查询。
要求：
1. 结合对话历史补全代词与省略的主语，使每条查询脱离上下文也能看懂
2. 每条查询换一个措辞角度（同义表述、关键实体、可能的原文术语）
3. 只输出查询本身，每行一条，不要编号、不要解释、不要标点前缀
4. 不要编造历史中没有出现的实体

对话历史：
{history}

用户问题：{question}
"""


class QueryRewriter:
    def __init__(self, s: Settings, llm: LLM):
        self.s = s
        self.llm = llm

    @staticmethod
    def _history_text(history: list[dict]) -> str:
        if not history:
            return "（无）"
        return "\n".join(f"{m['role']}: {m['content'][:200]}" for m in history[-6:])

    def _rule_based(self, question: str, history: list[dict]) -> list[str]:
        queries = [question]
        last_user = next(
            (m["content"] for m in reversed(history) if m["role"] == "user"), None
        )
        if last_user and any(p in question for p in PRONOUNS):
            # 朴素指代消解：用上一轮问题作为主题前缀，不做语义替换
            queries.append(f"{last_user.rstrip('？?')}，{question}")
        # 关键词视角：去掉疑问词与标点，便于 BM25 精确命中术语
        keywords = re.sub(r"[？?。，,、！!：:\s]+", " ", question)
        keywords = re.sub(r"^(请问|我想问|帮我查一下|如何|怎么|什么是|多少)", "", keywords).strip()
        if keywords and keywords != question:
            queries.append(keywords)
        return list(dict.fromkeys(queries))[: max(1, self.s.rewrite_query_count)]

    def rewrite(self, question: str, history: list[dict] | None = None) -> list[str]:
        history = history or []
        if not self.s.use_rewrite:
            return [question]
        if self.llm.name == "mock":
            return self._rule_based(question, history)

        prompt = REWRITE_PROMPT.format(
            n=self.s.rewrite_query_count,
            history=self._history_text(history),
            question=question,
        )
        try:
            raw = self.llm.complete(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
            )
            lines = [re.sub(r"^\s*[\d\-.•)+\s]+", "", ln).strip() for ln in raw.splitlines()]
            lines = [ln for ln in lines if 2 < len(ln) < 200]
            queries = list(dict.fromkeys([question] + lines))[: self.s.rewrite_query_count + 1]
            return queries or [question]
        except Exception as exc:
            log.warning("查询改写失败，降级为规则改写：%s", exc)
            return self._rule_based(question, history)
