"""
模块3：向量化与 ChromaDB 操作

约定：
- Embedding 使用 bge-small-zh-v1.5（sentence-transformers），模型名从 config.settings.embedding 读取。
- 向量库为 ChromaDB 持久化目录，路径与 collection 名从 config.settings.vector_store 读取。
- 构建：读取 data/chunks/chunks.json，逐条向量化后写入 ChromaDB 并持久化。
- 检索：向量检索（先取 vector_top_k 条）+ Reranker 重排序，再返回 top n_results 条（语义相关优先）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ChromaDB 与 sentence_transformers 延迟导入，便于未安装时只在使用时报错

def _get_embedding_model():
    """从本地加载 sentence_transformers 模型。"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError("请安装 sentence-transformers: pip install sentence-transformers")

    # 使用本地绝对路径（修改这里的路径为你的实际路径）
    local_model_path = r"E:\python_workplace\rag_assistant_project\model\bge-small-zh-v1.5"

    logger.info("从本地加载 embedding 模型: %s", local_model_path)

    return SentenceTransformer(local_model_path)


def _embed_texts(model, texts: List[str]) -> List[List[float]]:
    """对一批文本做向量化，返回 list of vectors。"""
    if not texts:
        return []
    emb = model.encode(texts, normalize_embeddings=True)
    return emb.tolist()


def _get_reranker_model():
    """延迟加载 Reranker（CrossEncoder），用于对向量检索结果重排序。"""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise ImportError("请安装 sentence-transformers: pip install sentence-transformers")
    model_name = r"E:\python_workplace\rag_assistant_project\model\bge-reranker-base"
    logger.info("从本地加载 reranker 模型: %s", model_name)
    return CrossEncoder(model_name)


def _rerank(
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int,
) -> List[Dict[str, Any]]:
    """
    对候选列表按 (query, content) 打分重排，返回按相关性降序的 top_k 条。
    candidates 每项为 { "content", "metadata", "score" }；返回项保留 metadata，score 改为 rerank 得分（越大越相关）。
    """
    if not candidates or top_k <= 0:
        return []
    if len(candidates) <= top_k:
        return candidates
    model = _get_reranker_model()
    pairs = [[query, c["content"]] for c in candidates]
    scores = model.predict(pairs)
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    indexed = list(zip(scores, candidates))
    indexed.sort(key=lambda x: x[0], reverse=True)
    out = []
    for score, c in indexed[:top_k]:
        out.append({
            "content": c["content"],
            "metadata": c["metadata"],
            "score": float(score),
        })
    return out


def build_from_chunks(
        chunks_path: Optional[Path] = None,
        persist_directory: Optional[Path] = None,
        collection_name: Optional[str] = None,
        clear_existing: bool = True,
        use_hnsw: bool = True,  # 新增参数控制是否启用 HNSW
        hnsw_m: int = 16,  # HNSW 参数：每个节点的最大连接数
        ef_construction: int = 200,  # HNSW 参数：索引构建时的搜索范围
) -> Path:
    """
    从 chunks.json 读取分块，用 bge-small-zh-v1.5 向量化后写入 ChromaDB 并持久化。
    支持 HNSW 近似最近邻搜索以提升检索速度。
    若 clear_existing 为 True，会先删除同名 collection 再写入（全量重建）。
    返回持久化目录路径。
    """
    import chromadb

    chunks_path = chunks_path or (settings.paths.data_chunks / "chunks.json")
    persist_directory = persist_directory or settings.vector_store.persist_directory
    collection_name = collection_name or settings.vector_store.collection_name

    if not chunks_path.exists():
        logger.error("chunks 文件不存在: %s", chunks_path)
        raise FileNotFoundError(str(chunks_path))

    raw = chunks_path.read_text(encoding="utf-8")
    chunks = json.loads(raw)
    if not isinstance(chunks, list):
        raise ValueError("chunks.json 应为数组")

    persist_directory = Path(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)

    model = _get_embedding_model()
    ids = [c["id"] for c in chunks]
    documents = [c["content"] for c in chunks]
    metadatas = []
    for c in chunks:
        meta = c.get("metadata", {})
        metadatas.append({
            k: (v if isinstance(v, (str, int, float, bool)) else str(v))
            for k, v in meta.items()
        })

    logger.info("正在向量化 %s 条 chunk ...", len(documents))
    embeddings = _embed_texts(model, documents)

    client = chromadb.PersistentClient(path=str(persist_directory))

    if clear_existing:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    # 配置索引参数
    collection_metadata = {"description": "politics_rag"}

    if use_hnsw:
        # 启用 HNSW 索引
        collection_metadata.update({
            "hnsw:space": "cosine",  # 距离度量，可选 "l2", "ip", "cosine"
            "hnsw:construction_ef": ef_construction,
            "hnsw:M": hnsw_m,
        })
        logger.info(f"启用 HNSW 索引: M={hnsw_m}, ef_construction={ef_construction}")

    # 创建 collection 时传入元数据配置
    coll = client.get_or_create_collection(
        name=collection_name,
        metadata=collection_metadata
    )

    # 分批 add
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        coll.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end],
        )

    logger.info("已写入 ChromaDB: %s，collection=%s，使用索引: %s",
                persist_directory, collection_name,
                "HNSW" if use_hnsw else "默认")
    return persist_directory


def load_client(persist_directory: Optional[Path] = None):
    """
    加载已存在的 ChromaDB 持久化客户端，用于检索。
    返回 chromadb.PersistentClient 实例。
    """
    import chromadb

    path = persist_directory or settings.vector_store.persist_directory
    if not Path(path).exists():
        logger.warning("ChromaDB 目录不存在: %s，请先运行预处理构建向量库", path)
    return chromadb.PersistentClient(path=str(path))


def search(
        query: str,
        n_results: int = 5,
        persist_directory: Optional[Path] = None,
        collection_name: Optional[str] = None,
        use_rerank: bool = True,
) -> List[Dict[str, Any]]:
    """
    对 query 做「向量检索 + Reranker 重排」，返回 top n_results 条（语义相关优先）。
    若 use_rerank 为 True：先向量检索 vector_top_k 条，再经 reranker 重排取 n_results；
    若为 False：仅向量检索，直接返回 n_results 条。
    每条为 { "content": str, "metadata": dict, "score": float }（重排后 score 为相关性，越大越相关）。
    """
    persist_directory = persist_directory or settings.vector_store.persist_directory
    collection_name = collection_name or settings.vector_store.collection_name
    vector_top_k = settings.reranker.vector_top_k

    client = load_client(persist_directory=persist_directory)
    coll = client.get_collection(name=collection_name)

    model = _get_embedding_model()
    q_emb = _embed_texts(model, [query])[0]

    n_retrieve = vector_top_k if use_rerank else n_results
    res = coll.query(
        query_embeddings=[q_emb],
        n_results=min(n_retrieve, coll.count()),
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])
    metas = res.get("metadatas", [[]])
    dists = res.get("distances", [[]])
    if docs:
        docs, metas, dists = docs[0], metas[0], dists[0]
    candidates = []
    for i in range(len(docs)):
        candidates.append({
            "content": docs[i] if i < len(docs) else "",
            "metadata": metas[i] if i < len(metas) else {},
            "score": float(dists[i]) if i < len(dists) else 0.0,
        })

    if use_rerank and candidates:
        return _rerank(query, candidates, top_k=n_results)
    return candidates[:n_results]
