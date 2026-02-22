"""
项目配置统一入口：所有模块只从这里读取配置，不要直接读 .env。

敏感参数（如 API Key）的存放方式：
- 实际值写在项目根目录的 .env 文件中（不提交到 Git）。
- .env.example 是模板，列出需要配置的变量名，克隆项目后复制为 .env 并填入真实值。
- 本文件通过 load_dotenv() 把 .env 载入环境变量，再用 os.getenv() 读入；
  各模块通过 from config.settings import settings 使用 settings.llm.api_key 等。
"""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel
from dotenv import load_dotenv
import os


load_dotenv()  # 加载 .env 到环境变量，供下面 os.getenv 使用


class Paths(BaseModel):
    """路径相关配置"""

    project_root: Path = Path(__file__).resolve().parents[1]
    data_raw: Path = project_root / "data" / "raw"
    data_processed: Path = project_root / "data" / "processed"
    data_chunks: Path = project_root / "data" / "chunks"
    data_chroma_db: Path = project_root / "data" / "chroma_db"


class LLMConfig(BaseModel):
    """大模型相关配置（基于阿里云百炼兼容 OpenAI 协议）"""

    api_key: str = os.getenv("BAILIAN_API_KEY", "")
    base_url: str = os.getenv(
        "BAILIAN_API_BASE",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    # 例如：deepseek-chat / qwen-turbo 等，在百炼控制台查看具体模型名
    model_name: str = os.getenv("LLM_MODEL_NAME", "deepseek-chat")


class EmbeddingConfig(BaseModel):
    """Embedding 相关配置（本地模型，如 bge-small-zh-v1.5）"""

    model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
    # 未来如果改为云端 embedding，这里可以增加 base_url / api_key 等


class VectorStoreConfig(BaseModel):
    """向量库（ChromaDB）相关配置"""

    collection_name: str = "politics_rag"
    persist_directory: Path = Paths().data_chroma_db


class RerankerConfig(BaseModel):
    """Reranker 相关配置（向量检索后的重排序，语义相关优先）"""

    model_name: str = os.getenv("RERANKER_MODEL_NAME", "BAAI/bge-reranker-base")
    vector_top_k: int = 20   # 向量检索先取多少条，再交给 rerank 取 top n_results


class ChunkConfig(BaseModel):
    """文本分块相关配置（先给一套默认值，后续可调）"""

    chunk_size: int = 500          # 每块大约多少字符
    chunk_overlap: int = 100       # 相邻块的重叠字符数
    separators: tuple[str, ...] = ("\n\n", "。", "！", "？", "\n")  # 优先按这些分隔


class Settings(BaseModel):
    """项目全局配置聚合"""

    paths: Paths = Paths()
    llm: LLMConfig = LLMConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    reranker: RerankerConfig = RerankerConfig()
    chunk: ChunkConfig = ChunkConfig()


settings = Settings()
