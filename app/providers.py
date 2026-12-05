"""模型 Provider 抽象层。

设计目标：上层检索/生成链路只依赖三个协议，不感知具体厂商。
- Embedder : 文本 -> 归一化稠密向量
- LLM      : 消息列表 -> 文本（支持流式）
- Reranker : (query, docs) -> 相关性分数

四种运行档位：
  1) 全 mock        ：零 Key / 零 Docker / 零模型下载，链路完整可跑（仅演示，不代表真实效果）
  2) 云 API         ：OpenAI 兼容协议，DeepSeek / 智谱 / 硅基流动 / 任意中转均可
  3) 轻量真实检索   ：fastembed + ONNX（约 90 MB 权重），零 Key、零 PyTorch
  4) 本地离线       ：Ollama（LLM）+ sentence-transformers（Embedding/Rerank），数据不出本机

密钥回退：同一厂商通常一个 Key 就能同时调用 LLM / Embedding / Rerank，
因此任一 *_API_KEY 为空时会回退到其他已填写的 Key；不同厂商分别填写时互不影响。
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from dataclasses import dataclass
from typing import Iterator, Protocol, Sequence

import httpx
import numpy as np
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from .config import Settings
from .logger import get_logger

log = get_logger(__name__)

# ------------------------------------------------------------
# 可重试的失败：第三方推理服务在突发流量下会返回 429/5xx，个别厂商
# （硅基流动实测）甚至会对限流返回 400 "The parameter is invalid"。
# 这些都不是请求内容的问题，退避重试即可；401/403/404 属于配置错误，
# 重试没有意义，直接失败并让调用方看到原因。
# 背景：2026-12-05 复现全量评测时，一次瞬时 400 打断了整轮 sensitivity
# 实验（已跑完的 ablation 报告保留、sensitivity 直接没有产出）。
# ------------------------------------------------------------
_RETRYABLE_STATUS = {400, 408, 409, 425, 429, 500, 502, 503, 504}
_RETRYABLE_EXC = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
    httpx.TimeoutException,
    httpx.TransportError,
)


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, _RETRYABLE_EXC):
        return True
    code = _status_code(exc)
    if code is not None:
        return code in _RETRYABLE_STATUS
    # 没有状态码的底层连接错误（断网、代理中断）同样值得重试
    return isinstance(exc, (ConnectionError, TimeoutError))


def _with_retry(fn, *, what: str, attempts: int = 4, base_delay: float = 1.0):
    """对幂等的模型调用做有限指数退避重试。

    只在可重试错误上退避，鉴权/参数类错误立即抛出；重试次数与退避时间都有上限，
    不会把一次配置错误放大成几十秒的等待。
    """
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - 需要按异常类型分流
            last = exc
            if i == attempts - 1 or not _is_retryable(exc):
                raise
            delay = base_delay * (2**i)
            log.warning(
                "%s失败（第 %d/%d 次）：%s；%.1fs 后重试", what, i + 1, attempts, exc, delay
            )
            time.sleep(delay)
    raise last  # pragma: no cover - 循环内必返回或抛出

_MOCK_STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "与", "及", "或", "一个", "这个", "那个",
    "吗", "呢", "请", "如何", "什么", "多少", "每个", "可以", "进行", "通过",
    "以及", "并且", "但是", "如果", "因为", "所以", "对于", "关于", "我们", "你们",
    "他们", "其中", "之后", "之前", "一些", "这些", "那些", "自己", "没有", "需要",
}


# ============================================================
# 协议
# ============================================================
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class LLM(Protocol):
    name: str

    def complete(self, messages: list[dict], temperature: float, max_tokens: int) -> str: ...

    def stream(self, messages: list[dict], temperature: float, max_tokens: int) -> Iterator[str]: ...


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...


def _use_hf_mirror(s: Settings) -> None:
    """本地权重档位：默认走国内可访问的 HF 镜像，尊重用户已设置的环境变量。

    hf-mirror 不支持 hf_xet 的 CAS 加速通道，启用镜像时需关闭 xet，
    否则大权重文件会卡在 cas-server.xethub.hf.co 上导致下载失败。
    """
    if s.hf_endpoint:
        os.environ.setdefault("HF_ENDPOINT", s.hf_endpoint)
        if "hf-mirror" in s.hf_endpoint:
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


# ============================================================
# Embedding
# ============================================================
class MockEmbedder:
    """离线演示：中文分词 + hashing trick 生成确定性向量。

    只反映词面重合，不具备语义泛化能力。用于让整个链路在无任何外部依赖时
    可以跑通、可以写测试；**不可用于产出对外引用的检索指标**。
    """

    name = "mock"

    def __init__(self, dim: int = 256):
        self.dim = dim

    @staticmethod
    def _features(text: str) -> list[tuple[str, float]]:
        """词特征主导、字符 bigram 平滑；过滤单字虚词以降低噪声。"""
        import jieba

        t = (text or "").lower()
        words = [
            w.strip()
            for w in jieba.lcut(t)
            if w.strip() and len(w.strip()) >= 2
            and not re.fullmatch(r"[\W_]+", w)
            and w.strip() not in _MOCK_STOPWORDS
        ]
        feats: list[tuple[str, float]] = [(w, 2.0) for w in words]
        feats += [(f"{a}\x01{b}", 1.0) for a, b in zip(words, words[1:])]
        compact = re.sub(r"\s+", "", t)
        feats += [(compact[i : i + 2], 0.5) for i in range(len(compact) - 1)]
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for feat, weight in self._features(text or ""):
                h = int(hashlib.md5(feat.encode("utf-8")).hexdigest()[:8], 16)
                vecs[i, h % self.dim] += weight
            vecs[i] = np.log1p(vecs[i])  # sublinear TF，抑制长文本偏置
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm
        return vecs


class OpenAICompatEmbedder:
    name = "openai_compat"

    def __init__(self, s: Settings):
        key = s.effective_embed_api_key
        if not key:
            raise ValueError(
                "EMBED_PROVIDER=openai_compat 但未配置 EMBED_API_KEY（或可复用的 LLM_API_KEY）。"
                "请在 .env 填入密钥，或改用 EMBED_PROVIDER=mock / local。"
            )
        self.client = OpenAI(
            base_url=s.embed_base_url, api_key=key, timeout=s.llm_timeout
        )
        self.model = s.embed_model
        self.dim = s.embed_dim
        self.batch_size = s.embed_batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            resp = _with_retry(
                lambda b=batch: self.client.embeddings.create(model=self.model, input=b),
                what=f"Embedding 请求（{len(batch)} 条）",
            )
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        if not vectors:
            return np.zeros((0, self.dim), dtype=np.float32)
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.shape[1] != self.dim:
            raise ValueError(
                f"Embedding 实际维度 {arr.shape[1]} 与 .env 中 EMBED_DIM={self.dim} 不一致。"
                f"请修正 EMBED_DIM 后执行 `python -m scripts.cli reset` 重建索引。"
            )
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


class LocalEmbedder:
    """本地权重，需 pip install -r requirements-optional.txt。"""

    name = "local"

    def __init__(self, s: Settings):
        _use_hf_mirror(s)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "EMBED_PROVIDER=local 需要 sentence-transformers："
                "pip install -r requirements-optional.txt"
            ) from exc
        try:
            self.model = SentenceTransformer(s.embed_model)
        except Exception as exc:
            raise RuntimeError(
                f"本地 Embedding 模型加载失败：{s.embed_model}。"
                f"首次运行需下载权重（HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}），"
                "也可把 EMBED_MODEL 指向本地已下载的绝对路径。原始错误：" + str(exc)
            ) from exc
        real_dim = self.model.get_sentence_embedding_dimension()
        self.dim = int(real_dim) if real_dim else s.embed_dim
        if self.dim != s.embed_dim:
            log.warning("模型维度 %s 与 EMBED_DIM=%s 不一致，已按模型真实维度覆盖", self.dim, s.embed_dim)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        arr = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(arr, dtype=np.float32)


class FastEmbedder:
    """轻量本地 Embedding：fastembed + ONNX Runtime，不依赖 PyTorch。

    BAAI/bge-small-zh-v1.5 权重约 90 MB、512 维，零 API Key 即可产出真实语义向量。
    查询侧走 query_embed（自动加 BGE 检索前缀），文档侧走 embed，避免短查询与
    长文档在同一语义空间里错配。
    """

    name = "fastembed"

    def __init__(self, s: Settings):
        _use_hf_mirror(s)
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ImportError(
                "EMBED_PROVIDER=fastembed 需要 fastembed："
                "pip install -r requirements-optional.txt"
            ) from exc
        cache = s.resolve(s.data_dir) / "fastembed"
        cache.mkdir(parents=True, exist_ok=True)
        try:
            self.model = TextEmbedding(model_name=s.embed_model, cache_dir=str(cache))
        except Exception as exc:
            raise RuntimeError(
                f"本地 ONNX Embedding 加载失败：{s.embed_model}。"
                f"首次运行需下载权重（HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}）。"
                "原始错误：" + str(exc)
            ) from exc
        probe = np.asarray(
            next(iter(self.model.embed(["维度探测"]))), dtype=np.float32
        ).reshape(-1)
        self.dim = int(probe.shape[0])
        if self.dim != s.embed_dim:
            log.warning("模型维度 %s 与 EMBED_DIM=%s 不一致，已按模型真实维度覆盖", self.dim, s.embed_dim)

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._normalize(np.asarray(list(self.model.embed(list(texts))), dtype=np.float32))

    def embed_query(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._normalize(
            np.asarray(list(self.model.query_embed(list(texts))), dtype=np.float32)
        )


# ============================================================
# LLM
# ============================================================
class NullLLM:
    """mock 档位占位：生成层会改用抽取式回答，不发起任何网络请求。"""

    name = "mock"

    def complete(self, messages, temperature, max_tokens) -> str:
        return ""

    def stream(self, messages, temperature, max_tokens) -> Iterator[str]:
        yield from ()


class OpenAICompatLLM:
    name = "openai_compat"

    def __init__(self, s: Settings, base_url: str | None = None, api_key: str | None = None):
        url = base_url or s.llm_base_url
        key = api_key or s.effective_llm_api_key
        if not key:
            raise ValueError(
                "LLM_PROVIDER=openai_compat 但未配置 LLM_API_KEY（或可复用的 EMBED_API_KEY）。"
                "请填 .env，或改用 LLM_PROVIDER=mock。"
            )
        self.client = OpenAI(base_url=url, api_key=key, timeout=s.llm_timeout)
        self.model = s.llm_model
        self.default_temperature = s.llm_temperature
        self.default_max_tokens = s.llm_max_tokens

    def complete(self, messages, temperature, max_tokens) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        return resp.choices[0].message.content or ""

    def stream(self, messages, temperature, max_tokens) -> Iterator[str]:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in resp:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# ============================================================
# Rerank
# ============================================================
class NoopReranker:
    name = "none"

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        return []


class OpenAICompatReranker:
    """硅基流动 / 智谱等提供的 /rerank 兼容端点。

    失败时由调用方降级为「不重排」，保证问答主链路不被旁路服务拖垮。
    """

    name = "openai_compat"

    def __init__(self, s: Settings):
        self.url = s.rerank_base_url.rstrip("/") + "/rerank"
        self.api_key = s.effective_rerank_api_key
        self.model = s.rerank_model
        self.timeout = s.llm_timeout
        if not self.api_key:
            raise ValueError("RERANK_PROVIDER=openai_compat 需要 RERANK_API_KEY 或任一可复用密钥")

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        payload = {
            "model": self.model,
            "query": query,
            "documents": list(texts),
            "top_n": len(texts),
            "return_documents": False,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        def _request() -> dict:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(self.url, json=payload, headers=headers)
                resp.raise_for_status()
                return resp.json()

        data = _with_retry(_request, what="Rerank 请求")
        items = data.get("results") or data.get("data") or []
        scores = [0.0] * len(texts)
        for item in items:
            idx = item.get("index")
            val = item.get("relevance_score", item.get("score", 0.0))
            if isinstance(idx, int) and 0 <= idx < len(scores):
                scores[idx] = float(val)
        return scores


class FastReranker:
    """轻量本地 Cross-Encoder：fastembed + ONNX Runtime，零 Key、不依赖 PyTorch。

    fastembed 0.9 起把 TextCrossEncoder 放在 fastembed.rerank.cross_encoder 子模块，
    未从包顶层导出，因此这里显式从子模块导入。默认 BAAI/bge-reranker-base 权重约 1.1 GB，
    与 Embedding 共用 var/fastembed 缓存目录。
    """

    name = "fastembed"

    def __init__(self, s: Settings):
        _use_hf_mirror(s)
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise ImportError(
                "RERANK_PROVIDER=fastembed 需要 fastembed>=0.4："
                "pip install -r requirements-optional.txt"
            ) from exc
        cache = s.resolve(s.data_dir) / "fastembed"
        cache.mkdir(parents=True, exist_ok=True)
        try:
            self.model = TextCrossEncoder(model_name=s.rerank_model, cache_dir=str(cache))
        except Exception as exc:
            raise RuntimeError(
                f"本地 ONNX Rerank 模型加载失败：{s.rerank_model}。"
                f"首次运行需下载权重（HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}），"
                "也可改用一个已支持的模型名。原始错误：" + str(exc)
            ) from exc

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        # TextCrossEncoder.rerank 返回与输入文档同序的 float 分数；
        # 调用方用 zip(candidate_ids, scores) 对齐，因此这里保持顺序。
        scores = list(self.model.rerank(query, list(texts)))
        return [float(x) for x in scores]


class LocalReranker:
    name = "local"

    def __init__(self, s: Settings):
        _use_hf_mirror(s)
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "RERANK_PROVIDER=local 需要 sentence-transformers："
                "pip install -r requirements-optional.txt"
            ) from exc
        try:
            self.model = CrossEncoder(s.rerank_model, max_length=512)
        except Exception as exc:
            raise RuntimeError(
                f"本地 Rerank 模型加载失败：{s.rerank_model}。"
                f"首次运行需下载权重（HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '')}），"
                "也可把 RERANK_MODEL 指向本地已下载的绝对路径。原始错误：" + str(exc)
            ) from exc

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        pairs = [(query, t) for t in texts]
        raw = self.model.predict(pairs, show_progress_bar=False)
        return [float(x) for x in np.asarray(raw).reshape(-1)]


# ============================================================
# 工厂
# ============================================================
@dataclass
class Providers:
    embedder: Embedder
    llm: LLM
    reranker: Reranker | None

    def summary(self) -> str:
        return (
            f"embed={self.embedder.name}({self.embedder.dim}d) "
            f"llm={self.llm.name} "
            f"rerank={self.reranker.name if self.reranker else 'none'}"
        )


def build_providers(s: Settings) -> Providers:
    # ---- Embedding ----
    if s.embed_provider == "mock":
        embedder: Embedder = MockEmbedder(s.embed_dim)
    elif s.embed_provider == "openai_compat":
        embedder = OpenAICompatEmbedder(s)
    elif s.embed_provider == "local":
        embedder = LocalEmbedder(s)
    elif s.embed_provider == "fastembed":
        embedder = FastEmbedder(s)
    else:
        raise ValueError(
            f"未知 EMBED_PROVIDER: {s.embed_provider}"
            "（可选 mock / openai_compat / fastembed / local）"
        )

    # ---- LLM ----
    if s.llm_provider == "mock":
        llm: LLM = NullLLM()
    elif s.llm_provider == "openai_compat":
        llm = OpenAICompatLLM(s)
    elif s.llm_provider == "local":
        # 兼容别名：local = 本机 Ollama 的 OpenAI 兼容端点
        llm = OpenAICompatLLM(
            s, base_url="http://localhost:11434/v1", api_key=s.llm_api_key or "ollama"
        )
    else:
        raise ValueError(f"未知 LLM_PROVIDER: {s.llm_provider}")

    # ---- Rerank ----
    reranker: Reranker | None = None
    if s.use_rerank or s.rerank_provider != "none":
        if s.rerank_provider == "openai_compat":
            reranker = OpenAICompatReranker(s)
        elif s.rerank_provider == "fastembed":
            reranker = FastReranker(s)
        elif s.rerank_provider == "local":
            reranker = LocalReranker(s)
        elif s.rerank_provider != "none":
            raise ValueError(f"未知 RERANK_PROVIDER: {s.rerank_provider}")

    log.info("providers | %s", Providers(embedder, llm, reranker).summary())
    return Providers(embedder, llm, reranker)
