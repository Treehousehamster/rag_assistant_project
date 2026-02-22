"""
模块2：文本分割与处理

约定：
- 输入：data/processed/processed_docs.json（data_loader 输出的文档数组）。
- 输出：data/chunks/chunks.json。单条结构：
  { "id": "chunk_id", "content": "分块文本", "metadata": { "source_doc_id", "chunk_index", "source_file", ... } }
- 分块策略（2+3 组合）：优先按 config.settings.chunk.separators（段落/句）切分；
  若某段仍超 chunk_size，再按下一级分隔符递归；若无法再分则用字符滑动窗口。最后按 chunk_size/overlap 合并成块。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _char_sliding_window(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """超长且无分隔符时：按字符滑动窗口分块，相邻块重叠 chunk_overlap 字符。"""
    if not text or chunk_size <= 0:
        return []
    step = max(1, chunk_size - chunk_overlap)
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += step
    return chunks


def _recursive_split(
    text: str,
    separators: List[str],
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    """
    分隔符优先递归切分：先用当前分隔符拆成段，若某段仍 > chunk_size 则用下一级分隔符递归，
    若无可用分隔符或段仍过长则用字符窗口。返回「段」列表（可能含较多小段）。
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    for i, sep in enumerate(separators):
        if sep in text:
            parts = text.split(sep)
            segments = []
            for j, p in enumerate(parts):
                part = (p + sep).strip() if j < len(parts) - 1 else p.strip()
                if not part:
                    continue
                if len(part) <= chunk_size:
                    segments.append(part)
                else:
                    rest_seps = separators[i + 1:] if i + 1 < len(separators) else []
                    if rest_seps:
                        segments.extend(
                            _recursive_split(part, rest_seps, chunk_size, chunk_overlap)
                        )
                    else:
                        segments.extend(
                            _char_sliding_window(part, chunk_size, chunk_overlap)
                        )
            return segments

    return _char_sliding_window(text, chunk_size, chunk_overlap)


def _merge_segments_with_overlap(
    segments: List[str],
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    """将段列表按 chunk_size 合并，相邻块之间重叠 chunk_overlap 字符。"""
    if not segments or chunk_size <= 0:
        return []
    overlap = max(0, min(chunk_overlap, chunk_size - 1))
    chunks = []
    cur = ""
    for s in segments:
        if len(cur) + len(s) <= chunk_size:
            cur += s
        else:
            if cur:
                chunks.append(cur)
            cur = (cur[-overlap:] if len(cur) >= overlap else cur) + s
    if cur.strip():
        chunks.append(cur)
    return chunks


def _split_into_chunks(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """
    主入口：先按分隔符优先递归得到段列表，再按 chunk_size/overlap 合并成块。
    """
    if not text or chunk_size <= 0:
        return []
    seps = separators if separators is not None else list(settings.chunk.separators)
    segments = _recursive_split(text, seps, chunk_size, chunk_overlap)
    return _merge_segments_with_overlap(segments, chunk_size, chunk_overlap)


def process_docs(
    docs: List[Dict[str, Any]],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    将文档列表按配置分块，返回 chunk 列表。
    每条 chunk 含 id, content, metadata（含 source_doc_id, chunk_index 及原 metadata 关键字段）。
    """
    size = chunk_size if chunk_size is not None else settings.chunk.chunk_size
    overlap = chunk_overlap if chunk_overlap is not None else settings.chunk.chunk_overlap
    seps = list(settings.chunk.separators)
    out = []
    for doc in docs:
        doc_id = doc.get("id", "")
        meta = doc.get("metadata", {})
        content = doc.get("content", "")
        parts = _split_into_chunks(content, size, overlap, separators=seps)
        for i, part in enumerate(parts):
            chunk_id = f"{doc_id}_chunk{i}"
            out.append({
                "id": chunk_id,
                "content": part,
                "metadata": {
                    "source_doc_id": doc_id,
                    "chunk_index": i,
                    "source_file": meta.get("source_file", ""),
                    "source_path": meta.get("source_path", ""),
                    "file_type": meta.get("file_type", ""),
                },
            })
    return out


def load_processed_docs(processed_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """从 data/processed/processed_docs.json 读取文档列表。"""
    path = processed_path or (settings.paths.data_processed / "processed_docs.json")
    if not path.exists():
        logger.error("processed 文件不存在: %s", path)
        return []
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, list):
        logger.error("processed_docs.json 应为数组")
        return []
    return data


def save_chunks(chunks: List[Dict[str, Any]], out_path: Optional[Path] = None) -> Path:
    """将 chunk 列表写入 data/chunks/chunks.json。"""
    path = out_path or (settings.paths.data_chunks / "chunks.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("已写入 %s，共 %s 条 chunk", path, len(chunks))
    return path


def run(
    processed_path: Optional[Path] = None,
    chunks_path: Optional[Path] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> Path:
    """
    从 processed_docs.json 读取文档，分块后写入 chunks.json。
    返回 chunks 文件路径。
    """
    docs = load_processed_docs(processed_path=processed_path)
    if not docs:
        logger.warning("无文档可分块")
        out_path = chunks_path or (settings.paths.data_chunks / "chunks.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("[]", encoding="utf-8")
        return out_path
    chunks = process_docs(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return save_chunks(chunks, out_path=chunks_path)
