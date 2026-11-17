"""FastAPI 服务：文档管理、建库、问答（SSE 流式）、检索参数热切换、状态查询。"""
from __future__ import annotations

import json
import shutil
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .generation.answer import AnswerEngine
from .index.bm25 import BM25Index
from .index.store import MetadataStore, VectorIndex
from .ingestion.pipeline import IngestPipeline
from .logger import get_logger
from .providers import build_providers
from .retrieval.pipeline import Retriever
from .schemas import AskRequest, AskResponse, IndexStatus, IngestResponse

log = get_logger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


class Runtime:
    """把所有组件绑定到同一个 Settings 实例，前端改参数可即时生效。"""

    def __init__(self, s: Settings):
        self.s = s
        self.providers = build_providers(s)
        self.store = MetadataStore(s)
        self.vectors = VectorIndex(s, self.providers.embedder.dim)
        self.bm25 = BM25Index(s)
        self.bm25.load()
        self.retriever = Retriever(s, self.providers, self.store, self.vectors, self.bm25)
        self.engine = AnswerEngine(s, self.providers, self.retriever, self.store)
        self.ingest = IngestPipeline(s, self.providers)


@lru_cache(maxsize=1)
def runtime() -> Runtime:
    return Runtime(get_settings())


class ConfigPatch(BaseModel):
    use_dense: bool | None = None
    use_sparse: bool | None = None
    use_rerank: bool | None = None
    use_rewrite: bool | None = None
    rrf_k: int | None = Field(default=None, ge=1, le=1000)
    final_top_k: int | None = Field(default=None, ge=1, le=20)
    min_relevance_score: float | None = Field(default=None, ge=0, le=1)
    enable_parent_chunk: bool | None = None

    def payload(self) -> dict:
        return self.model_dump(exclude_none=True)


def current_config(s: Settings) -> dict:
    return {
        "use_dense": s.use_dense,
        "use_sparse": s.use_sparse,
        "use_rerank": s.use_rerank,
        "use_rewrite": s.use_rewrite,
        "rrf_k": s.rrf_k,
        "final_top_k": s.final_top_k,
        "dense_top_k": s.dense_top_k,
        "sparse_top_k": s.sparse_top_k,
        "min_relevance_score": s.min_relevance_score,
        "enable_parent_chunk": s.enable_parent_chunk,
        "enable_abstain": s.enable_abstain,
    }


app = FastAPI(
    title="HybridRAG 知识库问答系统",
    version="1.0.0",
    description="混合检索 + RRF 融合 + Cross-Encoder 重排 + 引用溯源 + 消融评测",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index_page():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/status", response_model=IndexStatus)
def status():
    rt = runtime()
    docs, chunks = rt.store.counts()
    return IndexStatus(
        documents=docs,
        chunks=chunks,
        dimension=rt.providers.embedder.dim,
        backend=rt.s.vector_backend,
        embed_provider=rt.providers.embedder.name,
        llm_provider=rt.providers.llm.name,
        rerank_provider=(rt.providers.reranker.name if rt.providers.reranker else "none"),
        config=current_config(rt.s),
    )


@app.get("/api/config")
def get_config():
    return current_config(runtime().s)


@app.post("/api/config")
def patch_config(patch: ConfigPatch):
    rt = runtime()
    for key, value in patch.payload().items():
        setattr(rt.s, key, value)
    log.info("检索参数已更新 | %s", patch.payload())
    return {"ok": True, "config": current_config(rt.s)}


@app.get("/api/documents")
def list_documents():
    return {"documents": runtime().store.list_documents()}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    rt = runtime()
    docs = rt.store.list_documents()
    target = next((d for d in docs if d["doc_id"] == doc_id), None)
    ids = rt.store.delete_document(doc_id)
    rt.vectors.delete(ids)
    rt.bm25.build(rt.store.all_chunks())
    # 同步删除上传目录里的物理文件，否则下次建库时该文档会被重新索引「复活」
    if target:
        upload_dir = rt.s.resolve(rt.s.data_dir) / "uploads"
        candidate = upload_dir / Path(target["filename"]).name
        if candidate.is_file():
            candidate.unlink()
    return {"deleted": len(ids)}


@app.post("/api/ingest/sample", response_model=IngestResponse)
def ingest_sample():
    rt = runtime()
    docs, chunks, ms = rt.ingest.ingest_path(rt.s.resolve(rt.s.sample_dir))
    rt.bm25.load()
    return IngestResponse(
        documents=docs, chunks=chunks, elapsed_ms=round(ms, 2),
        dimension=rt.providers.embedder.dim, backend=rt.s.vector_backend,
    )


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest_upload(files: list[UploadFile] = File(...)):
    rt = runtime()
    upload_dir = rt.s.resolve(rt.s.data_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        dest = upload_dir / Path(f.filename or "unnamed").name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
    docs, chunks, ms = rt.ingest.ingest_path(upload_dir)
    rt.bm25.load()
    return IngestResponse(
        documents=docs, chunks=chunks, elapsed_ms=round(ms, 2),
        dimension=rt.providers.embedder.dim, backend=rt.s.vector_backend,
    )


@app.post("/api/reset")
def reset_index():
    rt = runtime()
    rt.ingest.clear_all()
    runtime.cache_clear()
    return {"ok": True}


@app.post("/api/session/clear")
def clear_session(session_id: str):
    runtime().store.clear_session(session_id)
    return {"ok": True}


@app.post("/api/ask")
def ask(req: AskRequest):
    rt = runtime()
    session_id = req.session_id or uuid.uuid4().hex[:16]
    history = rt.store.get_history(session_id)
    use_stream = req.stream if req.stream is not None else rt.s.stream_enabled

    if not use_stream:
        result = rt.engine.answer(req.question, history, req.top_k)
        rt.store.add_message(session_id, "user", req.question)
        rt.store.add_message(session_id, "assistant", result["answer"])
        rt.store.save_trace(session_id, result["trace"])
        return AskResponse(
            answer=result["answer"],
            citations=result["citations"],
            trace=result["trace"],
            session_id=session_id,
        )

    def event_stream():
        final_answer = ""
        final_trace: dict = {}
        try:
            for event in rt.engine.stream_events(req.question, history, req.top_k):
                if event["event"] == "delta":
                    final_answer += event["data"]["text"]
                if event["event"] == "done":
                    final_trace = event["data"]["trace"]
                yield "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"
        except Exception as exc:  # SSE 中途异常也要给前端一个可感知的结束信号
            log.exception("流式问答异常")
            yield "data: " + json.dumps(
                {"event": "error", "data": {"message": str(exc)}}, ensure_ascii=False
            ) + "\n\n"
        finally:
            if final_answer:
                rt.store.add_message(session_id, "user", req.question)
                rt.store.add_message(session_id, "assistant", final_answer)
                rt.store.save_trace(session_id, final_trace or {"question": req.question})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )
