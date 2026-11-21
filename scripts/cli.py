"""统一命令行入口。请在项目根目录执行：python -m scripts.cli <子命令>"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.providers import build_providers


def cmd_ingest(args) -> None:
    from app.ingestion.pipeline import IngestPipeline

    s = get_settings()
    providers = build_providers(s)
    docs, chunks, ms = IngestPipeline(s, providers).ingest_path(Path(args.path))
    print(f"建库完成：{docs} 篇文档 / {chunks} 个 chunk，耗时 {ms:.1f} ms")
    print(f"Embedding={providers.embedder.name}({providers.embedder.dim}d)  后端={s.vector_backend}")


def cmd_serve(args) -> None:
    import uvicorn

    print(f"启动服务：http://{args.host}:{args.port}  （API 文档 /docs）")
    uvicorn.run("app.server:app", host=args.host, port=args.port, reload=args.reload)


def cmd_evaluate(args) -> None:
    from app.evaluation.runner import run

    paths = run(args.suite, with_generation=args.with_generation)
    print("产出文件：")
    for p in paths:
        print("  -", p.relative_to(Path.cwd()) if p.is_relative_to(Path.cwd()) else p)


def cmd_ask(args) -> None:
    from app.generation.answer import AnswerEngine

    s = get_settings()
    providers = build_providers(s)
    result = AnswerEngine(s, providers).answer(args.question)
    print("\n[答案]\n" + result["answer"])
    print("\n[引用]")
    for c in result["citations"]:
        loc = f" / {c.heading_path}" if c.heading_path else ""
        print(f"  [{c.index}] {c.source}{loc}  score={c.score}")
    if args.trace:
        print("\n[Trace]\n" + json.dumps(result["trace"], ensure_ascii=False, indent=2))


def cmd_reset(args) -> None:
    """独立清理，不构造 VectorIndex。

    切换 Embedding 维度后，旧索引的维度校验会直接抛错；如果 reset 也走
    VectorIndex 构造，用户就陷入「要重建索引却无法执行 reset」的死锁。
    """
    import shutil

    from app.index.store import MetadataStore

    s = get_settings()
    for name in ("vectors.npy", "vector_ids.json", "vector_meta.json", "bm25.json"):
        p = s.index_dir / name
        if p.exists():
            p.unlink()
    store = MetadataStore(s)
    with store._conn() as conn:
        conn.executescript(
            "DELETE FROM chunks; DELETE FROM documents; DELETE FROM messages; DELETE FROM traces;"
        )
    if s.vector_backend == "qdrant":
        try:
            from qdrant_client import QdrantClient

            QdrantClient(url=s.qdrant_url, timeout=10).delete_collection(s.qdrant_collection)
        except Exception as exc:
            print(f"（Qdrant collection 未删除，可忽略：{exc}）")
    uploads = s.resolve(s.data_dir) / "uploads"
    if uploads.exists():
        shutil.rmtree(uploads, ignore_errors=True)
    print("本地索引、会话与 Trace 已清空（.env 与源码不受影响）")


def cmd_status(args) -> None:
    s = get_settings()
    providers = build_providers(s)
    print("运行档位：", providers.summary())
    print("向量后端：", s.vector_backend)
    print("检索参数：", json.dumps({
        "dense_top_k": s.dense_top_k, "sparse_top_k": s.sparse_top_k,
        "rrf_k": s.rrf_k, "final_top_k": s.final_top_k,
        "use_dense": s.use_dense, "use_sparse": s.use_sparse,
        "use_rerank": s.use_rerank, "use_rewrite": s.use_rewrite,
        "min_relevance_score": s.min_relevance_score,
    }, ensure_ascii=False, indent=2))


def cmd_doctor(args) -> None:
    """静态自检：不加载模型、不发起网络请求，只核对配置与已有索引是否自洽。

    用于真实模型档位切换前后的第一道检查：密钥是否齐备、索引维度是否匹配。
    """
    s = get_settings()
    env_path = s.resolve(".env")
    checks: list[tuple[str, bool, str]] = [
        (".env 存在", env_path.exists(), str(env_path)),
    ]

    for label, provider, key in (
        ("LLM 密钥", s.llm_provider, s.effective_llm_api_key),
        ("Embedding 密钥", s.embed_provider, s.effective_embed_api_key),
        ("Rerank 密钥", s.rerank_provider, s.effective_rerank_api_key),
    ):
        if provider == "openai_compat":
            checks.append((
                label, bool(key),
                "已配置（可来自其他接口的复用密钥）" if key else "缺失，请在 .env 填入 *_API_KEY",
            ))

    meta = s.index_dir / "vector_meta.json"
    if meta.exists():
        dim = json.loads(meta.read_text(encoding="utf-8")).get("dim")
        ok = dim == s.embed_dim
        checks.append((
            "索引维度一致", ok,
            f"索引 {dim}d / 配置 {s.embed_dim}d" + ("" if ok else "，需先执行 cli reset 重建索引"),
        ))
    else:
        checks.append(("索引状态", True, "尚未建库，评测时会自动从示例语料建库"))

    for name, ok, detail in checks:
        print(f"[{'OK' if ok else '!!'}] {name}: {detail}")

    print(
        "\n档位： "
        f"embed={s.embed_provider}({s.embed_dim}d) · llm={s.llm_provider} · "
        f"rerank={s.rerank_provider} · 向量后端={s.vector_backend}"
    )
    print("提示：切换 Embedding 模型后必须 `cli reset` 重建索引；"
          "`evaluate --with-generation` 会对每个样本调用 LLM，注意额度与耗时。")
    if any(not ok for _, ok, _ in checks):
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="HybridRAG 知识库问答系统")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="解析文档并建立索引")
    p.add_argument("--path", default="data/sample")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("serve", help="启动 Web 服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("evaluate", help="运行消融实验并生成报告")
    p.add_argument("--suite", default="ablation",
                   choices=["ablation", "sensitivity", "abstain", "all"])
    p.add_argument("--with-generation", action="store_true",
                   help="额外评测生成质量（会调用 LLM，注意额度）")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("ask", help="命令行单轮问答")
    p.add_argument("question")
    p.add_argument("--trace", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("reset", help="清空本地索引")
    p.set_defaults(func=cmd_reset)

    p = sub.add_parser("status", help="查看当前运行档位")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("doctor", help="静态自检配置与索引维度（不加载模型）")
    p.set_defaults(func=cmd_doctor)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
