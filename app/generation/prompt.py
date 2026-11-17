"""Prompt 与上下文组装。

三个抗幻觉设计：
  1. 上下文带稳定编号 [1][2]...，要求模型逐条标注引用
  2. Small-to-Big：检索命中的是小 chunk，但送进 Prompt 的是它的父块，避免语义被切断
  3. 明确的拒答指令：资料不足时必须说明缺失，而不是用参数化知识补全
"""
from __future__ import annotations

from ..config import Settings
from ..schemas import Chunk, Citation, Hit

SYSTEM_PROMPT = """你是一个严格基于企业知识库作答的助手。必须遵守以下规则：

1. 只能使用【参考资料】中的信息回答，禁止引入外部知识，禁止编造数字、日期、条款编号或结论。
2. 每一个关键结论后必须标注来源编号，格式如 [1] 或 [1][3]，编号对应参考资料的序号。
3. 若参考资料不足以回答问题，只输出：「知识库中没有找到相关依据」，并简要说明缺少哪方面信息，不要猜测。
4. 先给结论，再给依据；使用简洁中文，不要复述问题，不要输出参考资料原文的大段拷贝。
5. 不要提及「参考资料」这个词，直接把内容当作已知事实来陈述。
"""

ABSTAIN_ANSWER = (
    "知识库中没有找到相关依据。当前检索结果与您的问题相关度不足，"
    "为避免给出不可靠答案，我选择不作答。建议换个表述、补充关键词，"
    "或先上传包含相关内容的文档。"
)


def _context_text(hit: Hit, use_parent: bool) -> tuple[str, str]:
    """返回 (送进 Prompt 的文本, 用于引用展示的短文本)。"""
    chunk: Chunk = hit.chunk
    display = chunk.text.strip()
    if use_parent and chunk.parent_text:
        return chunk.parent_text.strip(), display
    return display, display


def build_context(hits: list[Hit], s: Settings) -> tuple[str, list[Citation], dict[int, int]]:
    """返回 (context 文本, 引用列表, 引用序号 -> hit 序号 的映射)。"""
    lines: list[str] = []
    citations: list[Citation] = []
    used = 0
    for index, hit in enumerate(hits, start=1):
        full, display = _context_text(hit, s.enable_parent_chunk)
        if used + len(full) > s.max_context_chars and lines:
            # 超预算时退化为子块，尽量多保留几条证据
            full = display
        if used + len(full) > s.max_context_chars and lines:
            break
        loc = f" / {hit.chunk.heading_path}" if hit.chunk.heading_path else ""
        page = f" 第{hit.chunk.page}页" if hit.chunk.page else ""
        lines.append(f"[{index}] 来源：{hit.chunk.source}{page}{loc}\n{full}\n")
        citations.append(
            Citation(
                index=index,
                chunk_id=hit.chunk.chunk_id,
                source=hit.chunk.source,
                heading_path=hit.chunk.heading_path,
                page=hit.chunk.page,
                text=display,
                score=round(hit.score, 6),
            )
        )
        used += len(full)
    return "\n".join(lines), citations, {c.index: c.index for c in citations}


def build_user_prompt(question: str, context: str) -> str:
    return f"【参考资料】\n{context}\n\n【问题】\n{question}\n\n【作答】\n"


def build_messages(question: str, context: str, history: list[dict] | None = None) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for item in (history or [])[-6:]:
        if item.get("role") in {"user", "assistant"} and item.get("content"):
            messages.append({"role": item["role"], "content": item["content"][:800]})
    messages.append({"role": "user", "content": build_user_prompt(question, context)})
    return messages
