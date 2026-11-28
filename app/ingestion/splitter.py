"""结构化切分：按语义边界优先、递归降级、重叠窗口，并支持 Small-to-Big 父块。

为什么不用固定长度硬切：硬切会把一个完整定义劈成两半，检索时两头都不完整。
这里的顺序是「标题/段落 > 句子 > 标点 > 字符」，尽量让语义单元保持完整。
"""
from __future__ import annotations

import hashlib
import re

from ..config import Settings
from ..schemas import Chunk
from .loader import ParsedDoc

SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " "]


def _atomize(text: str, size: int) -> list[str]:
    """把文本切成不超过 size 的原子片段，优先在高阶分隔符处断开。"""
    if len(text) <= size:
        return [text]
    for sep in SEPARATORS:
        if sep in text:
            pieces = text.split(sep)
            if len(pieces) > 1:
                parts = [p + sep for p in pieces[:-1]] + [pieces[-1]]
                parts = [p for p in parts if p.strip()]
                # 分隔符只出现在末尾（或整段只剩一个片段）时，切分结果与原文本
                # 完全相同，继续递归会无限展开；必须换下一级分隔符。
                # 例：600 字单句且只有结尾一个「。」——历史上这里会 RecursionError，
                # 直接把整个建库任务打断。
                if len(parts) <= 1:
                    continue
                out: list[str] = []
                for part in parts:
                    out.extend(_atomize(part, size))
                return out
    return [text[i : i + size] for i in range(0, len(text), size)]


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """贪心合并原子片段为块，块间保留 overlap 字符的重叠窗口。"""
    text = text.strip()
    if not text:
        return []
    atoms = _atomize(text, size)
    chunks: list[str] = []
    cur = ""
    for atom in atoms:
        if len(cur) + len(atom) <= size:
            cur += atom
        else:
            if cur.strip():
                chunks.append(cur.strip())
            tail = cur[-overlap:] if overlap > 0 else ""
            cur = tail + atom
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def _attach_parents(chunks: list[Chunk], max_parent_size: int) -> None:
    """Small-to-Big：检索用小 chunk（匹配精准），生成时用父 chunk（上下文完整）。

    同一标题路径下连续的子块聚合为一个父块；父文本回填到每个子块上。
    """
    groups: dict[tuple[str, str], list[Chunk]] = {}
    for c in chunks:
        key = (c.doc_id, c.heading_path or "__root__")
        groups.setdefault(key, []).append(c)

    for group in groups.values():
        batch: list[Chunk] = []
        acc = ""
        pid = ""

        def flush() -> None:
            nonlocal batch, acc, pid
            if not batch or not acc.strip():
                return
            pid = hashlib.sha256(acc.encode("utf-8")).hexdigest()[:16]
            parent_text = acc.strip()
            for item in batch:
                item.parent_id = pid
                item.parent_text = parent_text
            batch, acc = [], ""

        for c in group:
            if acc and len(acc) + len(c.text) > max_parent_size:
                flush()
            batch.append(c)
            acc += c.text + "\n"
        flush()


def build_chunks(doc: ParsedDoc, s: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        for piece in split_text(section.text, s.chunk_size, s.chunk_overlap):
            if len(piece.strip()) < 8:  # 丢弃无信息量的碎片
                continue
            raw = f"{doc.doc_id}|{len(chunks)}|{piece[:64]}"
            chunks.append(
                Chunk(
                    chunk_id=hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
                    doc_id=doc.doc_id,
                    text=piece,
                    source=doc.source,
                    heading_path=section.heading_path,
                    page=section.page,
                    meta={"filename": doc.filename},
                )
            )
    if s.enable_parent_chunk:
        _attach_parents(chunks, s.parent_chunk_size)
    return chunks
