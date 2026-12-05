"""把评测结果渲染成可放进 README / docs 的 Markdown 报告。

原则：报告只陈述脚本真实算出来的数字；演示档位（mock）会显著标注，
避免把链路验证数据误当成语义检索效果对外引用。
"""
from __future__ import annotations

from datetime import datetime

from ..config import Settings
from ..providers import Providers

def runtime_disclaimer(providers: Providers, with_generation: bool = False) -> str:
    """按实际档位生成声明。

    检索指标只依赖 Embedding，生成质量与拒答才依赖 LLM；两者必须分开标注，
    否则真实语义向量下跑出的检索结论会被 mock 档的免责声明一并否定。
    """
    e, llm = providers.embedder, providers.llm
    rr = providers.reranker
    lines = ["> **运行档位与结果适用范围**", ">"]
    if e.name == "mock":
        lines.append(
            "> - Embedding：`mock`（词面哈希向量）——指标只反映词面重合与链路可用性，"
            "**不构成语义检索效果的证明，请勿作为真实检索效果对外引用**。"
        )
    else:
        lines.append(
            f"> - Embedding：`{e.name}`（{e.dim}d，真实语义向量）——"
            "检索指标（Hit@K / MRR / nDCG / 覆盖度 / 延迟）来自真实模型，可对外引用。"
        )
    if llm.name == "mock":
        lines.append(
            "> - LLM：`mock`（抽取式回答）——生成质量、Faithfulness 与拒答结果为降级实现，"
            "需在真实 LLM 档位下复现后才能对外引用。"
        )
    else:
        lines.append(f"> - LLM：`{llm.name}`——生成质量指标来自真实模型调用。")
    if rr is None or rr.name == "none":
        lines.append("> - Rerank：未配置，消融组中的重排步骤未生效，主结果表已标注「降级」。")
    else:
        lines.append(f"> - Rerank：`{rr.name}`，重排步骤已生效。")
    if with_generation:
        lines.append("> - 本次开启生成评测，会对每个样本调用 LLM，注意额度与耗时。")
    lines.append(
        "> - 评测集为随仓库附带的演示语料，规模有限；请替换为与实际业务场景相关、"
        "由自己标注的语料后再引用结论。"
    )
    return "\n".join(lines)


def _fmt(v, suffix="") -> str:
    return "N/A" if v is None else f"{v}{suffix}"


def _status_text(status: str, failed: int) -> str:
    if status == "skipped":
        return "跳过"
    if failed:
        return f"部分失败（{failed} 条）"
    return "降级" if status == "degraded" else "正常"


def render_ablation_report(
    suite: str,
    results: list[dict],
    s: Settings,
    providers: Providers,
    golden_count: int,
    doc_count: int,
    chunk_count: int,
    with_generation: bool,
) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    k = s.final_top_k
    lines = [
        f"# HybridRAG 评测报告 · {suite}",
        "",
        f"- 生成时间：{now}",
        f"- 评测集：`{s.golden_set}`（{golden_count} 条）",
        f"- 语料规模：{doc_count} 篇文档 / {chunk_count} 个 chunk",
        f"- 运行档位：Embedding={providers.embedder.name}({providers.embedder.dim}d) · "
        f"LLM={providers.llm.name} · Rerank={providers.reranker.name if providers.reranker else 'none'} · "
        f"向量后端={s.vector_backend}",
        f"- 生成评测：{'已开启' if with_generation else '未开启（仅检索指标）'}",
        "",
        "## 指标定义",
        "",
        f"| 指标 | 含义 |",
        f"| --- | --- |",
        f"| Hit@{k} | Top-{k} 中至少命中一个相关 chunk 的样本占比 |",
        f"| MRR@{k} | 第一个相关 chunk 名次倒数的均值 |",
        f"| nDCG@{k} | 二值相关性下的折损累积增益 |",
        f"| Precision@{k} | Top-{k} 中相关 chunk 占比 |",
        f"| Keyword coverage | 多跳问题必须覆盖的关键事实被 Top-{k} 命中的比例 |",
        f"| 延迟 | 单次检索全链路耗时（含改写、双路召回、融合、重排） |",
        "",
        "相关性判定为「来源文件匹配 且 chunk 文本含必须出现的原文关键词」，不依赖 chunk_id。",
        "",
        "## 主结果",
        "",
        f"| 配置 | Hit@{k} | MRR@{k} | nDCG@{k} | Precision@{k} | 覆盖度 | 平均延迟 | P95 | 状态 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for r in results:
        m = r.get("metrics") or {}
        lat = r.get("latency") or {}
        status = r.get("status", "ok")
        note = r.get("note") or ""
        cells = [
            f"`{r['name']}`" + (f"<br>{note}" if note else ""),
            _fmt(m.get(f"hit@{k}")),
            _fmt(m.get(f"mrr@{k}")),
            _fmt(m.get(f"ndcg@{k}")),
            _fmt(m.get(f"precision@{k}")),
            _fmt(m.get(f"keyword_coverage@{k}")),
            _fmt(lat.get("mean_ms"), " ms"),
            _fmt(lat.get("p95_ms"), " ms"),
            _status_text(status, r.get("failed", 0)),
        ]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")

    failures = [(r["name"], e) for r in results for e in (r.get("errors") or [])]
    if failures:
        lines += [
            "",
            "> **部分样本失败**：下列样本在重试后仍失败，已从指标中剔除（分母相应变小），"
            "结果需谨慎引用。",
            "",
        ]
        for name, e in failures[:20]:
            lines.append(f"> - `{name}` / {e['id']}：{e['error']}")
        if len(failures) > 20:
            lines.append(f"> - ……另有 {len(failures) - 20} 条，完整列表见同名 JSON 的 `errors` 字段")

    # 自动结论：只比较真实跑出来的两组
    baseline = next((r for r in results if r["name"].startswith("A_")), None)
    hybrid = next(
        (r for r in results if r["name"].startswith("C_") or "rrf_k=60" in r["name"]),
        results[0] if results else None,
    )
    if baseline and hybrid and baseline.get("metrics") and hybrid.get("metrics"):
        b = baseline["metrics"].get(f"hit@{k}", 0)
        h = hybrid["metrics"].get(f"hit@{k}", 0)
        delta = h - b
        lines += [
            "",
            "## 自动结论",
            "",
            f"- 纯向量基线 Hit@{k} = {b:.4f}，混合检索（RRF）= {h:.4f}，绝对变化 {delta:+.4f}。",
            "- 精确编号类问题（错误码、参数名、金额）通常由 BM25 路拉回；同义表述类问题更依赖向量路，"
            "可在下方分组结果中核对。",
        ]
        if b >= 0.99 and h >= 0.99:
            lines += [
                "",
                f"> **指标饱和提示**：两组 Hit@{k} 均达到 {b:.4f}，当前评测集在该档位下缺乏区分度，"
                "不能据此判断策略优劣。建议补充难例（同义改写、跨文档多跳、含干扰项的近似表述）、"
                "扩大样本量，或改用 Hit@1 / MRR / nDCG 观察排序差异。",
            ]
        if providers.embedder.name == "mock":
            lines += [
                "",
                "> **为什么这一档里纯 BM25 可能反而最高？** 离线 mock 的向量由词面哈希生成，"
                "本质是一个更弱的稀疏检索，缺少语义泛化能力；而本评测集以精确编号、参数名、金额为主，"
                "因此 BM25 单路占优是预期现象，**不能据此得出「混合检索无效」的结论**。"
                "切换到真实 Embedding（BGE-M3 等）后，向量路才能贡献同义表述召回，请重新运行本套件。",
            ]

    # 分组结果（取混合组）
    if hybrid and hybrid.get("per_type"):
        lines += ["", "## 按题型分组（混合检索组）", "", "| 题型 | 样本数 | Hit@{} | MRR@{} | 覆盖度 |".format(k, k),
                  "| --- | ---: | ---: | ---: | ---: |"]
        for t, m in hybrid["per_type"].items():
            lines.append(
                f"| {t} | {m.get('count',0)} | {m.get(f'hit@{k}','N/A')} | "
                f"{m.get(f'mrr@{k}','N/A')} | {m.get(f'keyword_coverage@{k}','N/A')} |"
            )

    if with_generation:
        lines += ["", "## 生成质量", "", "| 配置 | 答案关键词覆盖 | Faithfulness |", "| --- | ---: | ---: |"]
        for r in results:
            g = r.get("generation") or {}
            lines.append(
                f"| `{r['name']}` | {_fmt(g.get('answer_keyword_coverage'))} | {_fmt(g.get('faithfulness'))} |"
            )
        lines += ["", "Faithfulness 为 LLM-as-judge 的 0/1 均值；离线 mock 档位无评判模型，记为 N/A。"]

    lines += [
        "",
        "## 复现",
        "",
        "```bash",
        "python -m scripts.cli reset",
        "python -m scripts.cli ingest --path data/sample",
        "python -m scripts.cli evaluate --suite " + suite
        + (" --with-generation" if with_generation else ""),
        "```",
        "",
        "完整数值与逐条明细见同目录下同名 `.json` 文件。",
        "",
        runtime_disclaimer(providers, with_generation),
    ]
    return "\n".join(lines)


def render_abstain_report(result: dict, s: Settings, providers: Providers) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = result.get("details", [])
    lines = [
        "# HybridRAG 拒答能力评测",
        "",
        f"- 生成时间：{now}",
        f"- 评测集：`evals/abstain_set.jsonl`（{len(rows)} 条，均为语料中不存在依据的问题）",
        f"- 拒答阈值 `MIN_RELEVANCE_SCORE`：{s.min_relevance_score}",
        f"- 运行档位：Embedding={providers.embedder.name} · LLM={providers.llm.name}",
        f"- **拒答准确率：{result.get('accuracy', 0):.4f}**",
        "",
        "## 逐条结果",
        "",
        "| 问题 | 是否拒答 | 判定依据 |",
        "| --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| {r['question']} | {'是' if r['abstained'] else '否'} | {r.get('reason','')} |")
    if s.min_relevance_score <= 0 and providers.llm.name == "mock":
        lines += [
            "",
            "> **本次结果不构成能力结论**：`MIN_RELEVANCE_SCORE=0` 且 LLM 为 mock 抽取式，"
            "既无相似度阈值拦截也无模型拒答判断，准确率为 0 是配置所致而非模型缺陷。",
        ]
    elif s.min_relevance_score <= 0:
        lines += [
            "",
            "> **阈值未启用，结果来自 LLM 拒答判断**：`MIN_RELEVANCE_SCORE=0` 表示未做相似度拦截，"
            "本次拒答由真实 LLM 依据 Prompt 中的「无依据时拒答」规则判定。"
            "该结果反映模型遵循指令的能力；若需相似度层的召回拒答，请标定阈值后重跑。",
        ]
    lines += [
        "",
        "> 若启用相似度阈值，mock 档位下余弦分数分布与真实 Embedding 完全不同，"
        "阈值必须在真实模型下重新标定；本评测集仅 5 条，样本量不足以形成能力结论。",
        "",
        runtime_disclaimer(providers),
    ]
    return "\n".join(lines)
