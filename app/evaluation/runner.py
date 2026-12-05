"""消融实验执行器。

设计要点：
- 五组配置只改 Settings，不重建模型，保证组间差异只来自检索策略本身
- 检索评测不调用 LLM，零成本、可反复跑；--with-generation 才额外评测生成质量
- 每组逐条明细、耗时分布、分组指标全部落盘为 JSON，报告由 report.py 渲染
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from ..config import Settings, get_settings, override
from ..evaluation.metrics import (
    aggregate,
    answer_keyword_coverage,
    evaluate_one,
    faithfulness,
    group_by_type,
    latency_stats,
)
from ..evaluation.report import render_ablation_report, render_abstain_report
from ..generation.answer import AnswerEngine
from ..index.bm25 import BM25Index
from ..index.store import MetadataStore, VectorIndex
from ..ingestion.pipeline import IngestPipeline
from ..logger import get_logger
from ..providers import Providers, build_providers
from ..retrieval.pipeline import Retriever

log = get_logger(__name__)

BASE_OFF = {
    "use_rerank": False,
    "use_rewrite": False,
    "enable_parent_chunk": False,
    "enable_abstain": False,  # 检索评测阶段关闭拒答，避免阈值干扰召回指标
}

ABLATION_GROUPS = [
    ("A_dense_only", "纯向量检索（基线）", {**BASE_OFF, "use_dense": True, "use_sparse": False}),
    ("B_bm25_only", "纯 BM25 关键词检索", {**BASE_OFF, "use_dense": False, "use_sparse": True}),
    ("C_hybrid_rrf", "向量 + BM25，RRF 融合", {**BASE_OFF, "use_dense": True, "use_sparse": True}),
    ("D_hybrid_rerank", "C + Cross-Encoder 精排", {**BASE_OFF, "use_dense": True, "use_sparse": True, "use_rerank": True}),
    ("E_full_pipeline", "D + 查询改写 + Small-to-Big", {**BASE_OFF, "use_dense": True, "use_sparse": True, "use_rerank": True, "use_rewrite": True, "enable_parent_chunk": True}),
]

SENSITIVITY_GROUPS = [
    (f"rrf_k={k}", f"RRF k={k}", {**BASE_OFF, "use_dense": True, "use_sparse": True, "rrf_k": k})
    for k in (10, 30, 60, 100, 200)
]


def load_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                items.append(json.loads(line))
    return items


def ensure_index(base: Settings, providers: Providers):
    """索引为空时自动用示例语料建库，保证评测命令开箱即用。"""
    store = MetadataStore(base)
    docs, chunks = store.counts()
    if chunks == 0:
        log.warning("索引为空，自动从示例语料建库")
        IngestPipeline(base, providers).ingest_path(base.resolve(base.sample_dir))
        docs, chunks = store.counts()
    vectors = VectorIndex(base, providers.embedder.dim)
    bm25 = BM25Index(base)
    bm25.load()
    # 预热分词器：第一次调用会触发 jieba 词典构建（数百毫秒），不预热就会被
    # 算进第一组的第一条样本，把平均延迟抬到 P95 之上（历史上 B 组出现过这个现象）。
    bm25.search("预热", 1)
    return store, vectors, bm25, docs, chunks


def _run_group(
    name: str,
    label: str,
    cfg: dict,
    base: Settings,
    providers: Providers,
    store: MetadataStore,
    vectors: VectorIndex,
    bm25: BM25Index,
    items: list[dict],
    with_generation: bool,
) -> dict:
    s = override(base, **cfg)
    k = s.final_top_k
    retriever = Retriever(s, providers, store, vectors, bm25)
    engine = AnswerEngine(s, providers, retriever, store) if with_generation else None

    status = "ok"
    note = label
    if cfg.get("use_rerank") and (providers.reranker is None or providers.reranker.name == "none"):
        status = "degraded"
        note = label + "（未配置 RERANK_PROVIDER，重排未生效）"

    rows: list[dict] = []
    latencies: list[float] = []
    gen_rows: list[dict] = []
    details: list[dict] = []
    errors: list[dict] = []
    started = time.perf_counter()

    for item in items:
        try:
            result = retriever.retrieve(item["question"], top_k=k)
        except Exception as exc:  # noqa: BLE001 - 单条样本失败不应让整轮评测归零
            # 长跑评测最怕「跑到第 300 条挂了，前面全白跑」。这里把失败样本单独记下来，
            # 指标只按成功样本统计，报告里显式标注失败条数，避免把部分结果当成完整结论。
            log.error("样本检索失败 | %s | %s: %s", item.get("id", "?"), type(exc).__name__, exc)
            errors.append({"id": item.get("id", "?"), "error": f"{type(exc).__name__}: {exc}"})
            continue
        chunks = [h.chunk for h in result.hits]
        row = evaluate_one(chunks, item, k)
        row.update({"id": item["id"], "type": item.get("type", "unknown"), "k": k})
        rows.append(row)
        latencies.append(result.stages_ms.get("total_ms", 0.0))
        details.append({
            "id": item["id"], "question": item["question"],
            "top_sources": [c.source for c in chunks],
            "metrics": {key: round(v, 4) for key, v in row.items() if isinstance(v, float)},
        })

        if engine is not None:
            try:
                gen = engine.answer(item["question"], top_k=k)
            except Exception as exc:  # noqa: BLE001 - 生成失败不应抹掉同一条的检索指标
                log.error("样本生成失败 | %s | %s: %s", item["id"], type(exc).__name__, exc)
                errors.append({
                    "id": item["id"],
                    "error": f"generation {type(exc).__name__}: {exc}",
                })
                continue
            answer = gen["answer"]
            gen_rows.append({
                "answer_keyword_coverage": answer_keyword_coverage(answer, item),
                "faithfulness": faithfulness(
                    providers.llm, answer, [c.text for c in chunks]
                ),
            })

    if errors and status == "ok":
        status = "partial"

    gen_summary: dict = {}
    if gen_rows:
        cover = [g["answer_keyword_coverage"] for g in gen_rows]
        faith = [g["faithfulness"] for g in gen_rows if g["faithfulness"] is not None]
        gen_summary = {
            "answer_keyword_coverage": round(sum(cover) / len(cover), 4),
            "faithfulness": round(sum(faith) / len(faith), 4) if faith else None,
        }

    elapsed = (time.perf_counter() - started) * 1000
    log.info("评测组完成 | %-20s Hit@%s=%.4f 耗时=%.0fms 失败=%s", name, k,
             aggregate(rows).get(f"hit@{k}", 0), elapsed, len(errors))
    return {
        "name": name, "label": label, "note": note, "status": status,
        "config": cfg, "metrics": aggregate(rows),
        "per_type": group_by_type(rows),
        "latency": latency_stats(latencies),
        "generation": gen_summary,
        "failed": len(errors),
        "errors": errors,
        "details": details,
        "wall_ms": round(elapsed, 2),
    }


def run_ablation_suite(
    suite: str, base: Settings, providers: Providers, with_generation: bool
) -> list[Path]:
    golden_path = base.resolve(base.golden_set)
    if not golden_path.exists():
        raise FileNotFoundError(f"评测集不存在：{golden_path}")
    items = load_jsonl(golden_path)
    store, vectors, bm25, docs, chunks = ensure_index(base, providers)
    groups = ABLATION_GROUPS if suite == "ablation" else SENSITIVITY_GROUPS

    results = [
        _run_group(name, label, cfg, base, providers, store, vectors, bm25, items, with_generation)
        for name, label, cfg in groups
    ]

    out_dir = base.resolve("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "suite": suite, "generated_at": ts, "with_generation": with_generation,
        "golden_set": str(base.golden_set), "sample_count": len(items),
        "runtime": {
            "embed_provider": providers.embedder.name,
            "embed_dim": providers.embedder.dim,
            "llm_provider": providers.llm.name,
            "rerank_provider": providers.reranker.name if providers.reranker else "none",
            "vector_backend": base.vector_backend,
        },
        "results": results,
    }
    json_path = out_dir / f"{suite}_{ts}.json"
    md_path = out_dir / f"{suite}_{ts}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(
        render_ablation_report(suite, results, base, providers, len(items), docs, chunks, with_generation),
        encoding="utf-8",
    )
    print_summary(results, base.final_top_k)
    log.info("报告已生成 | %s | %s", md_path.name, json_path.name)
    return [md_path, json_path]


def run_abstain_suite(base: Settings, providers: Providers) -> list[Path]:
    path = base.resolve("evals/abstain_set.jsonl")
    if not path.exists():
        raise FileNotFoundError(f"拒答评测集不存在：{path}")
    items = load_jsonl(path)
    store, vectors, bm25, _, _ = ensure_index(base, providers)
    retriever = Retriever(base, providers, store, vectors, bm25)
    engine = AnswerEngine(base, providers, retriever, store)

    details = []
    for item in items:
        gen = engine.answer(item["question"])
        abstained = bool(gen["trace"].get("abstained")) or "知识库中没有找到相关依据" in gen["answer"]
        details.append({
            "id": item["id"], "question": item["question"],
            "expected": True, "abstained": abstained,
            "reason": item.get("reason", ""),
            "answer_preview": gen["answer"][:120],
        })
    accuracy = sum(1 for d in details if d["abstained"]) / max(1, len(details))
    result = {"accuracy": accuracy, "details": details}

    out_dir = base.resolve("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = out_dir / f"abstain_{ts}.md"
    json_path = out_dir / f"abstain_{ts}.json"
    md_path.write_text(render_abstain_report(result, base, providers), encoding="utf-8")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("拒答准确率 | %.4f（%s 条）", accuracy, len(details))
    return [md_path, json_path]


def print_summary(results: list[dict], k: int) -> None:
    header = f"{'配置':<22}{'Hit@'+str(k):>10}{'MRR@'+str(k):>10}{'nDCG@'+str(k):>10}{'覆盖度':>10}{'平均耗时':>12}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        m = r.get("metrics") or {}
        lat = r.get("latency") or {}
        print(
            f"{r['name']:<22}"
            f"{m.get(f'hit@{k}', 0):>10.4f}"
            f"{m.get(f'mrr@{k}', 0):>10.4f}"
            f"{m.get(f'ndcg@{k}', 0):>10.4f}"
            f"{m.get(f'keyword_coverage@{k}', 0):>10.4f}"
            f"{str(lat.get('mean_ms', 0)) + ' ms':>12}"
        )
    print("=" * len(header) + "\n")


def run(suite: str, with_generation: bool = False, base: Settings | None = None) -> list[Path]:
    base = base or get_settings()
    providers = build_providers(base)
    outputs: list[Path] = []
    if suite in {"ablation", "sensitivity", "all"}:
        targets = ["ablation", "sensitivity"] if suite == "all" else [suite]
        for target in targets:
            outputs.extend(run_ablation_suite(target, base, providers, with_generation))
    if suite in {"abstain", "all"}:
        outputs.extend(run_abstain_suite(base, providers))
    if not outputs:
        raise ValueError(f"未知评测套件：{suite}（可选 ablation / sensitivity / abstain / all）")
    return outputs
