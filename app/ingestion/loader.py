"""文档解析：PDF / DOCX / Markdown / TXT -> 带结构化信息的 Section 列表。

解析阶段保留三样东西，直接决定后续检索质量：
  1) heading_path：Markdown 标题层级路径，用于按语义边界分块与引用展示
  2) page：PDF 页码，用于引用溯源
  3) 清洗后的正文：去除页眉页脚、独立页码行、多余空白
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..logger import get_logger

log = get_logger(__name__)
SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf", ".docx"}


@dataclass
class Section:
    text: str
    page: int | None = None
    heading_path: str = ""


@dataclass
class ParsedDoc:
    doc_id: str
    filename: str
    source: str
    sections: list[Section] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _make_doc_id(filename: str) -> str:
    """按文件名做稳定 ID：同名文件重新上传视为「更新」而非新增，便于增量索引。"""
    return hashlib.sha256(filename.encode("utf-8")).hexdigest()[:16]


def _parse_markdown(text: str) -> list[Section]:
    sections: list[Section] = []
    stack: dict[int, str] = {}
    buf: list[str] = []

    def heading() -> str:
        return " > ".join(stack[k] for k in sorted(stack))

    def flush() -> None:
        body = clean_text("\n".join(buf))
        if body:
            sections.append(Section(text=body, heading_path=heading()))
        buf.clear()

    for line in clean_text(text).split("\n"):
        m = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            stack[level] = title
            for k in list(stack):
                if k > level:
                    del stack[k]
            buf.append(title)  # 标题本身也进入正文，利于标题类问题的召回
        else:
            buf.append(line)
    flush()
    return sections


def _parse_plain(text: str) -> list[Section]:
    # 按空行分段，段落是最自然的语义边界
    parts = [clean_text(p) for p in re.split(r"\n\s*\n", clean_text(text))]
    return [Section(text=p) for p in parts if p]


def _parse_pdf(path: Path) -> list[Section]:
    # PyMuPDF 1.24+ 提供 `pymupdf` 这个名字，2.x 起旧的 `fitz` 已标记弃用
    # （import 时会发 FutureWarning），未来版本可能移除，因此优先用新名字。
    try:
        import pymupdf as fitz
    except ImportError:  # 老版本 PyMuPDF 只提供 fitz
        import fitz

    with fitz.open(str(path)) as doc:
        pages = [clean_text(p.get_text("text")) for p in doc]

    # 启发式去页眉页脚：在过半页面首/尾重复出现的短行视为模板文本
    heads: Counter[str] = Counter()
    tails: Counter[str] = Counter()
    for text in pages:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if lines:
            heads[lines[0]] += 1
            tails[lines[-1]] += 1
    threshold = max(2, int(len(pages) * 0.5))
    boiler = {ln for ln, c in heads.items() if c >= threshold and len(ln) < 40}
    boiler |= {ln for ln, c in tails.items() if c >= threshold and len(ln) < 40}

    sections: list[Section] = []
    for page_no, text in enumerate(pages, start=1):
        lines = [
            ln.strip()
            for ln in text.split("\n")
            if ln.strip() and ln.strip() not in boiler and not re.fullmatch(r"[-–—\s]*\d{1,4}[-–—\s]*", ln)
        ]
        body = clean_text("\n".join(lines))
        if body:
            sections.append(Section(text=body, page=page_no))
    return sections


def _parse_docx(path: Path) -> list[Section]:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    blocks: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            blocks.append(para.text.strip())
    for table in doc.tables:
        rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        if rows:
            blocks.append("[表格]\n" + "\n".join(rows))
    text = clean_text("\n\n".join(blocks))
    return [Section(text=p) for p in re.split(r"\n\s*\n", text) if p.strip()]


def load_file(path: Path) -> ParsedDoc:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件类型 {suffix}，当前支持：{sorted(SUPPORTED_SUFFIXES)}")

    if suffix in {".md", ".markdown", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        sections = _parse_markdown(text) if suffix != ".txt" else _parse_plain(text)
    elif suffix == ".pdf":
        sections = _parse_pdf(path)
    else:
        sections = _parse_docx(path)

    sections = [s for s in sections if s.text.strip()]
    if not sections:
        log.warning("文件无有效文本内容：%s", path.name)
    return ParsedDoc(
        doc_id=_make_doc_id(path.name),
        filename=path.name,
        source=path.name,
        sections=sections,
    )


def iter_files(root: Path) -> list[Path]:
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_SUFFIXES else []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
