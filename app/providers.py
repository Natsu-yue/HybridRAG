"""模型 Provider 抽象层。

设计目标：上层检索/生成链路只依赖三个协议，不感知具体厂商。
- Embedder : 文本 -> 归一化稠密向量
- LLM      : 消息列表 -> 文本（支持流式）
- Reranker : (query, docs) -> 相关性分数

三种运行档位：
  1) 全 mock        ：零 Key / 零 Docker / 零模型下载，链路完整可跑（仅演示，不代表真实效果）
  2) 云 API         ：OpenAI 兼容协议，DeepSeek / 智谱 / 硅基流动 / 任意中转均可
  3) 本地离线       ：Ollama（LLM）+ sentence-transformers（Embedding/Rerank），数据不出本机
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterator, Protocol, Sequence

import httpx
import numpy as np
from openai import OpenAI

from .config import Settings
from .logger import get_logger

log = get_logger(__name__)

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


# ============================================================
# Embedding
# ============================================================
class MockEmbedder:
    """离线演示：中文分词 + hashing trick 生成确定性向量。

    只反映词面重合，不具备语义泛化能力。用于让整个链路在无任何外部依赖时
    可以跑通、可以写测试、可以录演示 GIF；**不可用于产出对外引用的评测指标**。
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
        if not s.embed_api_key:
            raise ValueError(
                "EMBED_PROVIDER=openai_compat 但未配置 EMBED_API_KEY。"
                "请在 .env 填入密钥，或改用 EMBED_PROVIDER=mock / local。"
            )
        self.client = OpenAI(
            base_url=s.embed_base_url, api_key=s.embed_api_key, timeout=s.llm_timeout
        )
        self.model = s.embed_model
        self.dim = s.embed_dim
        self.batch_size = s.embed_batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + self.batch_size]]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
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
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "EMBED_PROVIDER=local 需要 sentence-transformers："
                "pip install -r requirements-optional.txt"
            ) from exc
        self.model = SentenceTransformer(s.embed_model)
        real_dim = self.model.get_sentence_embedding_dimension()
        self.dim = int(real_dim) if real_dim else s.embed_dim
        if self.dim != s.embed_dim:
            log.warning("模型维度 %s 与 EMBED_DIM=%s 不一致，已按模型真实维度覆盖", self.dim, s.embed_dim)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        arr = self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(arr, dtype=np.float32)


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
        key = api_key or s.llm_api_key
        if not key:
            raise ValueError(
                "LLM_PROVIDER=openai_compat 但未配置 LLM_API_KEY。"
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
        self.api_key = s.rerank_api_key or s.embed_api_key
        self.model = s.rerank_model
        self.timeout = s.llm_timeout
        if not self.api_key:
            raise ValueError("RERANK_PROVIDER=openai_compat 需要 RERANK_API_KEY 或 EMBED_API_KEY")

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        payload = {
            "model": self.model,
            "query": query,
            "documents": list(texts),
            "top_n": len(texts),
            "return_documents": False,
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(self.url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        items = data.get("results") or data.get("data") or []
        scores = [0.0] * len(texts)
        for item in items:
            idx = item.get("index")
            val = item.get("relevance_score", item.get("score", 0.0))
            if isinstance(idx, int) and 0 <= idx < len(scores):
                scores[idx] = float(val)
        return scores


class LocalReranker:
    name = "local"

    def __init__(self, s: Settings):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "RERANK_PROVIDER=local 需要 sentence-transformers："
                "pip install -r requirements-optional.txt"
            ) from exc
        self.model = CrossEncoder(s.rerank_model, max_length=512)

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
    else:
        raise ValueError(f"未知 EMBED_PROVIDER: {s.embed_provider}")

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
        elif s.rerank_provider == "local":
            reranker = LocalReranker(s)
        elif s.rerank_provider != "none":
            raise ValueError(f"未知 RERANK_PROVIDER: {s.rerank_provider}")

    log.info("providers | %s", Providers(embedder, llm, reranker).summary())
    return Providers(embedder, llm, reranker)
