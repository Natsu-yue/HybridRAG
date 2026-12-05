# HybridRAG · 混合检索知识库问答系统

> 一个从零实现、可消融、可评测的 RAG 系统：混合检索 + RRF 融合 + Cross-Encoder 精排 + 引用溯源 + 低置信拒答。

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688) ![License](https://img.shields.io/badge/License-MIT-green) ![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)

**不是 LangChain 套壳，也不是 Dify / RAGFlow 二次配置。** 建库、切分、双路召回、RRF 融合、重排、引用绑定、评测指标全部自己实现，每一层都能单独关掉做对照实验。设计目标是让「为什么这样改、改完提升多少」有数据可讲，而不是罗列用了哪些库。

---

## 1. 要解决什么问题

朴素 RAG（PDF 切块 → 向量库 → Top-K → 塞进 Prompt）在真实语料上有三个稳定复现的失败：

| 现象 | 根因 | 本项目的对应设计 |
| --- | --- | --- |
| 问 `ERR-4021`、参数名、金额、条款号，明明文档里有却检索不到 | 稠密向量会把精确字符串平滑掉，字面专名区分度低 | BM25 稀疏路与向量路并行召回，RRF 融合 |
| 答案断章取义，一句话被切成两半 | 固定长度硬切破坏语义边界 | 标题层级感知分块 + 递归降级切分 + 重叠窗口 |
| 资料里没有，模型照样编一段 | 无来源约束、无置信度判断 | 强制引用编号、上下文仅来自检索结果、低相似度拒答 |

再加两个工程问题：**效果没法证明**（没有评测集和消融实验），以及**换台机器就跑不起来**（强依赖 Docker / GPU / API Key）。这两点在本项目里同样被当作一等公民处理。

---

## 2. 效果与架构

![系统架构](docs/architecture.svg)

链路可以压缩成两行文字：

```
建库：PDF/DOCX/MD/TXT → 清洗 → 标题感知分块 → BGE-M3 向量 + jieba/BM25 → SQLite + 向量索引
问答：Query → 改写/多路扩写 → 双路 Top-50 → RRF(k=60) → 精排 Top-20 候选 → Top-5 → 父块组装 → LLM 流式 + 引用
```

核心特性：

- **混合检索**：稠密向量与 BM25 并行召回，倒数排名融合，无需归一化、无需调权重
- **查询改写**：多轮指代消解 + Multi-Query 扩写，无 LLM 时自动降级为规则实现
- **Small-to-Big**：用小 chunk 保证匹配精度，用父 chunk 保证生成时上下文完整
- **引用溯源**：答案标注 `[1][2]`，前端可展开原文、来源文件、页码与命中分数
- **拒答机制**：最高语义相似度低于阈值时明确说明「知识库中没有找到相关依据」
- **全链路 Trace**：改写后 query、各路命中与排名、每阶段耗时、Token 估算，前端一键查看
- **三档运行**：零配置离线演示 / 云 API / 本地 Ollama，改 `.env` 即可切换，代码零改动
- **增量索引**：同名文档重新上传即更新，不影响其他文档
- **一键消融评测**：五组配置 + RRF k 敏感性 + 拒答评测，输出 Markdown 报告与逐条 JSON 明细

Web 界面包含文档上传、流式对话、引用展开、检索参数实时开关和 Trace 抽屉。启动后访问 `http://127.0.0.1:8000`。

---

## 3. 五分钟跑起来

### 档位 0：零配置（不需要 API Key、不需要 Docker、不下载模型）

```bash
git clone https://gitee.com/Natsu_yue/hybrid-rag.git
cd hybrid-rag
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# 国内网络装不上时加镜像：
#   pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
# 需要逐位复现版本时改用锁文件：
#   pip install -r requirements.lock
cp .env.example .env
python -m scripts.cli ingest --path data/sample       # 建库
python -m scripts.cli serve                           # 打开 http://127.0.0.1:8000
```

默认值就是离线演示档：Embedding 用确定性词面哈希向量，生成用抽取式回答。**它的用途是验证整条链路能跑通、能录演示、能跑测试，不代表真实语义检索效果**，界面顶部会有明确提示。

另开一个终端验证检索与评测：

```bash
python -m scripts.cli ask "ERR-4021 怎么处理" --trace
python -m scripts.cli evaluate --suite ablation
python -m pytest tests -q
```

### 档位 1：接入云 API（推荐，效果最好）

直接从完整样例起步：

```bash
cp .env.real.example .env      # 然后只填 LLM_API_KEY
python -m scripts.cli doctor   # 静态自检密钥与索引维度，不加载模型、不发请求
make real-eval                 # reset → ingest → evaluate --suite all --with-generation
```

同一厂商的 Key 可通用于三类接口：只填 `LLM_API_KEY` 即可，`EMBED_API_KEY` / `RERANK_API_KEY` 为空时会自动回退复用；若三类接口分属不同厂商，再分别填写各自的 `*_BASE_URL` 与 `*_API_KEY`。以下为硅基流动示例（BGE-M3 与重排模型有免费额度；DeepSeek / 智谱 / 任意 OpenAI 兼容中转同理）：

```dotenv
LLM_PROVIDER=openai_compat
LLM_BASE_URL=https://api.siliconflow.cn/v1
LLM_API_KEY=sk-xxxx
LLM_MODEL=THUDM/GLM-4-9B-0414     # 免费在架的非推理模型，响应约 0.6 秒

EMBED_PROVIDER=openai_compat
EMBED_BASE_URL=https://api.siliconflow.cn/v1
EMBED_MODEL=BAAI/bge-m3
EMBED_DIM=1024                    # 必须等于模型真实维度

RERANK_PROVIDER=openai_compat
RERANK_BASE_URL=https://api.siliconflow.cn/v1
RERANK_MODEL=BAAI/bge-reranker-v2-m3
USE_RERANK=false                  # 消融实验的 D/E 组会临时打开
```

> **切换 Embedding 模型必须重建索引**：`python -m scripts.cli reset && python -m scripts.cli ingest --path data/sample`。`doctor` 会比对已有索引维度与 `EMBED_DIM`，不一致时直接提示先 reset，不会静默产出错误结果。
>
> `RERANK_PROVIDER` 决定是否加载重排模型，`USE_RERANK` 只是运行时开关。D/E 组会临时打开 `USE_RERANK`，因此要真正验证精排收益，必须在 `.env` 配置 provider；否则报告会如实标注「降级」。

其他云厂商：DeepSeek 用 `https://api.deepseek.com`（结尾无 `/v1`）+ `deepseek-flash`（旧的 `deepseek-chat` 已停用）；智谱用 `https://open.bigmodel.cn/api/paas/v4` + `glm-4-flash`。因为全部走 OpenAI 兼容协议，切换不改一行代码。

### 档位 2：完全本地离线（数据不出本机）

**只要真实语义检索指标时，不需要 Ollama、也不需要任何 Key**：装轻量 ONNX Embedding 即可，检索评测不调用 LLM。想要真实重排也一并零 Key 搞定——fastembed 内置 ONNX Cross-Encoder。

```bash
make install-fastembed                      # 或 pip install "fastembed>=0.4,<1"
cp .env.example .env
# 在 .env 中设置：
#   EMBED_PROVIDER=fastembed
#   EMBED_MODEL=BAAI/bge-small-zh-v1.5     512 维中文模型，ONNX 权重约 90 MB
#   EMBED_DIM=512
#   HF_ENDPOINT=https://hf-mirror.com      国内镜像；启用时会自动关闭 hf_xet
#   LLM_PROVIDER=mock                      生成仍用抽取式，不影响检索指标
# 打开真实本地重排（可选，首次需下载约 1.1 GB 权重）：
#   RERANK_PROVIDER=fastembed
#   RERANK_MODEL=BAAI/bge-reranker-base
#   USE_RERANK=true
python -m scripts.cli doctor
make local-eval                             # reset → ingest → evaluate --suite all
```

BGE 类模型对查询语句需要检索前缀，检索层会自动走 `embed_query`，文档侧仍走 `embed`。本地重排复用同一套镜像与 `var/fastembed` 缓存，`Rerank()` 按输入顺序返回分数与候选块对齐；不配置 provider 时 D/E 组会在报告里如实标注「降级」。报告始终区分「真实检索指标」与「mock 生成 / 拒答降级实现」，两类结论不会互相污染。注意本地重排逐对推理，延迟会从毫秒级升到秒级，这是用精度换耗时的取舍。

若还要本地生成（会引入 PyTorch 与数 GB 权重）：

```bash
pip install "sentence-transformers>=3.0.0"
ollama pull qwen2.5:7b && ollama serve
```

```dotenv
LLM_PROVIDER=local                            # 自动指向 http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
EMBED_PROVIDER=local
EMBED_MODEL=BAAI/bge-m3
RERANK_PROVIDER=fastembed                   # 本地真实重排；换成 local 则走 sentence-transformers
```

### 档位 3：换生产级向量库

```bash
docker compose up -d qdrant
# .env: VECTOR_BACKEND=qdrant
python -m scripts.cli reset && python -m scripts.cli ingest --path data/sample
```

`VectorIndex` 对上层暴露同一套 `add / delete / search` 接口，memory 与 Qdrant 后端可随时互换。

---

## 4. 配置速查

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `LLM_PROVIDER` / `EMBED_PROVIDER` | `mock` | `mock` / `openai_compat` / `local` |
| `RERANK_PROVIDER` | `none` | `none` / `openai_compat` / `local` |
| `VECTOR_BACKEND` | `memory` | `memory`（numpy 持久化）/ `qdrant` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `480` / `80` | 分块字符数与重叠窗口 |
| `ENABLE_PARENT_CHUNK` | `true` | Small-to-Big 父块 |
| `DENSE_TOP_K` / `SPARSE_TOP_K` | `50` / `50` | 两路各自召回量 |
| `RRF_K` | `60` | RRF 平滑常数，越小越强调头部 |
| `FINAL_TOP_K` | `5` | 进入 Prompt 的证据条数 |
| `USE_DENSE` / `USE_SPARSE` | `true` | 单路对照组开关，也是消融实验自变量 |
| `USE_REWRITE` / `USE_RERANK` | `false` | 查询改写与精排开关 |
| `MIN_RELEVANCE_SCORE` | `0.0` | 拒答阈值，`0` 表示关闭；**需在真实 Embedding 下重新标定** |
| `HF_ENDPOINT` | `https://hf-mirror.com` | 本地权重下载镜像，仅在 `*_PROVIDER=local` 时生效 |

完整注释见 [`.env.example`](.env.example)（离线档）与 [`.env.real.example`](.env.real.example)（真实模型档）。Web 界面左侧可以实时开关检索参数，改完直接提问即可对比。

---

## 5. 评测：怎么证明优化有效

```bash
python -m scripts.cli evaluate --suite ablation        # 五组消融
python -m scripts.cli evaluate --suite sensitivity     # RRF k ∈ {10,30,60,100,200}
python -m scripts.cli evaluate --suite abstain         # 拒答准确率
python -m scripts.cli evaluate --suite all --with-generation
```

报告与逐条明细输出到 `evals/results/`（该目录已被 `.gitignore` 排除，需本地生成）。

五组配置：

| 组 | 配置 | 想证明什么 |
| --- | --- | --- |
| A | 纯向量 | 基线，暴露精确编号漏召回 |
| B | 纯 BM25 | 对照组，暴露同义表述漏召回 |
| C | 向量 + BM25，RRF 融合 | 混合检索是否真的优于任一单路 |
| D | C + Cross-Encoder 精排 | 双塔召回后交叉编码是否提升 Top-5 质量 |
| E | D + 查询改写 + Small-to-Big | 查询侧与上下文侧的增量收益 |

指标：Hit@K、MRR@K、nDCG@K、Precision@K、关键词覆盖率、平均/P95 延迟，并按 `exact / semantic / multi_hop` 三类题型分组统计。相关性判定用「来源文件 + 原文必须出现的关键词」，不写死 chunk_id，换分块策略后评测集依然有效。

> **关于数字，请务必注意**
>
> 本仓库**不预置任何评测结果**。任何对外引用的指标，都应当是在配置真实 Embedding 与 LLM 后，亲自运行 `make eval` 得到的输出。
> 离线 mock 档位生成的表格只能说明链路可运行，不代表真实语义检索效果；评测报告里也内置了同样的警示。

> **复现性**：2026-12-05 用干净克隆 + 新建 venv 重跑过一遍，五组检索指标与第 3 轮记录逐位一致（MRR / nDCG / 覆盖度到 4 位小数）。需要精确版本时用 `requirements.lock`；延迟与生成类指标随网络和第三方模型版本波动，不作为复现目标。

评测集见 [`evals/golden_set.jsonl`](evals/golden_set.jsonl)（42 条，含同义改写、干扰数字、跨文档多跳难例）与 [`evals/abstain_set.jsonl`](evals/abstain_set.jsonl)（5 条），构造方式与指标定义详见 [`docs/评测方法.md`](docs/评测方法.md)。**建议换成与你的实际业务场景相关、由自己标注的语料**，这份示例语料只用于演示。

> 真实档位下的实跑结果、踩过的坑与下一轮方向，见 [`docs/迭代记录.md`](docs/迭代记录.md)；报告文件在 `evals/results/` 本地生成，仓库不预置。

---

## 6. 项目结构

```
HybridRAG/
├── app/
│   ├── config.py              # pydantic-settings，全部配置来自 .env
│   ├── providers.py           # LLM / Embedding / Rerank 三个协议 + 三档实现 + 工厂
│   ├── schemas.py             # Chunk / Hit / Trace / HTTP 模型
│   ├── ingestion/             # loader(解析清洗) · splitter(切分) · pipeline(建库)
│   ├── index/                 # store(SQLite + 双后端向量索引) · bm25(中文倒排)
│   ├── retrieval/             # rewrite(改写) · fusion(RRF) · pipeline(检索编排)
│   ├── generation/            # prompt(上下文/引用) · answer(流式/拒答/Trace)
│   ├── evaluation/            # metrics · runner(消融) · report(报告)
│   ├── server.py              # FastAPI：上传/建库/问答/参数热切换
│   └── static/index.html      # 零构建单页前端
├── data/sample/               # 三篇演示语料
├── evals/                     # Golden Set 与评测产出
├── docs/                      # 架构设计 / 评测方法 / 技术问答
├── scripts/cli.py             # ingest / serve / ask / evaluate / reset / status
└── tests/                     # 不依赖任何外部服务的单元测试
```

---

## 7. 关键设计复盘

1. **为什么 RRF 而不是分数加权相加**：余弦分在 0~1，BM25 分可能到 30+，直接相加需要归一化且对分数分布敏感；RRF 只依赖排名，尺度无关、对异常值鲁棒，`k` 是唯一超参，还能单独做敏感性实验。
2. **为什么不重度依赖编排框架**：核心链路约几百行，每一层都能被关掉做消融。这样才能讲清「BM25 的 idf 怎么算」「RRF 的 k 影响什么」，也便于定位召回问题，比说「我调了 LangChain 的 retriever」更有说服力。
3. **分块**：先按 Markdown 标题层级分节，再按 `\n\n > \n > 。 > ， > 字符` 递归降级切分，最后贪心合并并保留 overlap。标题路径既参与向量化，也作为引用展示信息。
4. **Small-to-Big**：检索用小 chunk 提升匹配精度，生成时替换为父 chunk 避免语义被截断；父块按标题路径分组聚合，避免跨章节拼接。
5. **幻觉控制三道闸**：Prompt 强制「只能用参考资料 + 必须标注编号 + 资料不足就说明缺失」；上下文只来自检索结果；最高语义相似度低于阈值直接拒答。生成层还会把引用编号与原文片段一并落库到 Trace。
6. **降级设计**：Rerank 服务异常时自动退回融合排序，LLM 改写失败时退回规则改写，向量库维度不匹配时明确报错而不是静默出错。旁路服务不允许拖垮主链路。
7. **增量索引**：`doc_id` 由文件名稳定哈希生成，同名文档重传先删旧 chunk 与对应向量再写入；BM25 采用全量重建（演示级语料下开销可忽略，生产可换 Elasticsearch / Qdrant sparse）。

更完整的设计推导见 [`docs/架构设计.md`](docs/架构设计.md)，评测定义见 [`docs/评测方法.md`](docs/评测方法.md)，
每轮真实模型的实跑结果、发现的问题与下一轮方向见 [`docs/迭代记录.md`](docs/迭代记录.md)，
常见问题见 [`docs/技术问答.md`](docs/技术问答.md)。

---

## 8. Roadmap

- [ ] 接入 Elasticsearch / Qdrant sparse 实现真正增量的稀疏索引
- [ ] HyDE 与命题级分块（proposition chunking）作为可选策略
- [ ] 基于 RAGAS 的 Faithfulness / Answer Relevancy 全量评测
- [ ] 多租户知识库隔离与文档级权限过滤
- [ ] 检索结果缓存与语义缓存，降低重复问题的 Token 开销

---

## 9. 分发与部署

仓库已托管在 Gitee，如需推送到自己的 fork 或镜像：

```bash
git remote add origin https://gitee.com/Natsu_yue/hybrid-rag.git
git push -u origin main
```

Fork 或克隆后，按[第 3 节](#3-五分钟跑起来)的档位 0 即可零配置启动；`docker-compose.yml` 只用于可选的 Qdrant 档位，主链路不依赖 Docker。

`.gitignore` 已排除 `.env`、索引数据、上传文档、模型权重、评测产出、本地工作区数据与所有缓存。**推送前请确认 `git status` 里没有 `.env`**，密钥进入公开仓库会造成不可逆的泄露。

---

## License

[MIT](LICENSE) · 示例语料为虚构内容，仅用于演示。
