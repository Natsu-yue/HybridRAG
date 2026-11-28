"""全局配置：全部来自 .env，支持 model_copy(update=...) 生成消融实验变体。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_env: str = "dev"
    log_level: str = "INFO"

    # LLM
    llm_provider: str = "mock"  # mock | openai_compat | local(=ollama, 复用兼容端点)
    llm_base_url: str = "https://api.siliconflow.cn/v1"
    llm_api_key: str = ""
    # 硅基流动的 DeepSeek-V3 已下线；GLM-4-9B-0414 是免费在架的非推理模型
    llm_model: str = "THUDM/GLM-4-9B-0414"
    llm_timeout: int = 60
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1024

    # Embedding
    embed_provider: str = "mock"  # mock | openai_compat | fastembed | local
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str = ""
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = 512
    embed_batch_size: int = 16

    # Rerank
    rerank_provider: str = "none"  # none | openai_compat | fastembed | local
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # 精排后保留几条由 FINAL_TOP_K 决定，不单独设 RERANK_TOP_N。

    # 向量后端
    vector_backend: str = "memory"  # memory | qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "hybridrag"

    # 切分
    chunk_size: int = 480
    chunk_overlap: int = 80
    enable_parent_chunk: bool = True
    parent_chunk_size: int = 1200

    # 检索
    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    use_dense: bool = True
    use_sparse: bool = True
    use_rerank: bool = False
    use_rewrite: bool = False
    rewrite_query_count: int = 2
    rerank_candidates: int = 20
    final_top_k: int = 5
    min_relevance_score: float = 0.0
    enable_abstain: bool = True

    # 生成
    max_context_chars: int = 6000
    stream_enabled: bool = True

    # 本地权重下载镜像（EMBED_PROVIDER=local / RERANK_PROVIDER=local 时生效）
    hf_endpoint: str = "https://hf-mirror.com"

    # 路径
    data_dir: str = "./var"
    sample_dir: str = "./data/sample"
    golden_set: str = "./evals/golden_set.jsonl"

    # --------------------------------------------------------
    # 密钥回退：同一厂商一个 Key 通常可通用于三类接口。
    # 只在对应字段为空时回退；不同厂商分别填写时互不影响。
    # --------------------------------------------------------
    @property
    def effective_llm_api_key(self) -> str:
        return self.llm_api_key or self.embed_api_key or self.rerank_api_key

    @property
    def effective_embed_api_key(self) -> str:
        return self.embed_api_key or self.llm_api_key or self.rerank_api_key

    @property
    def effective_rerank_api_key(self) -> str:
        return self.rerank_api_key or self.embed_api_key or self.llm_api_key

    def resolve(self, p: str | Path) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (ROOT / q)

    @property
    def index_dir(self) -> Path:
        d = self.resolve(self.data_dir) / "index"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def db_path(self) -> Path:
        return self.resolve(self.data_dir) / "metadata.db"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def override(base: Settings | None = None, **changes) -> Settings:
    """生成一份配置变体，供消融实验使用，不污染全局单例。"""
    return (base or get_settings()).model_copy(update=changes, deep=True)
