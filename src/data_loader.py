"""
模块1：多格式数据加载与清洗

约定：
- 输入：config.settings.paths.data_raw（data/raw），递归子目录；只处理指定扩展名。
- 支持格式：.txt .md .html .htm .pdf .docx
- 输出：data/processed/processed_docs.json（UTF-8）。单条结构：
  { "id": "唯一id", "content": "清洗后正文", "metadata": { "source_file", "source_path", "file_type" } }，整体为数组。
- 单文件失败只打日志并记入失败列表，不中断；结束后打印失败汇总。文本做简单清洗。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config.settings import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

# 支持的后缀与对应加载函数（按需注册）
SUPPORTED_SUFFIXES = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}


def _clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_text(path: Path, encodings: tuple[str, ...] = ("utf-8", "gbk", "gb2312", "latin-1")) -> str:
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, OSError):
            continue
    raise ValueError(f"无法解码: {path}")


def _load_pdf(path: Path) -> str:
    """使用 pdfplumber 解析 PDF 文本，便于后续扩展表格处理。"""
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("请安装 pdfplumber: pip install pdfplumber")
    with pdfplumber.open(path) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)


def _load_docx(path: Path) -> str:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("请安装 python-docx: pip install python-docx")
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def _load_html(path: Path) -> str:
    """
    HTML 按块级元素提取正文，便于后续按「元素边界」分块（2+3 组合）。
    按 p, h1..h6, div, li 等逐块取文本，块与块之间用 \\n\\n 分隔。
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("请安装 beautifulsoup4: pip install beautifulsoup4")
    raw = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    block_tags = ["p", "h1", "h2", "h3", "h4", "h5", "h6", "div", "li", "td", "th"]
    blocks = []
    for tag in block_tags:
        for el in soup.find_all(tag):
            t = el.get_text(separator=" ", strip=True)
            if t:
                blocks.append(t)
    if blocks:
        return "\n\n".join(blocks)
    return soup.get_text(separator="\n", strip=True)


def _load_one(path: Path, root: Path) -> Optional[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return None
    loaders = {
        ".txt": lambda p: _load_text(p),
        ".md": lambda p: _load_text(p),
        ".html": _load_html,
        ".htm": _load_html,
        ".pdf": _load_pdf,
        ".docx": _load_docx,
    }
    try:
        raw = loaders[suffix](path)
    except Exception as e:
        logger.error("加载失败 %s: %s", path, e)
        return None
    content = _clean_text(raw)
    if not content:
        logger.warning("清洗后为空: %s", path)
        return None
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    doc_id = path.stem + "_" + str(hash(rel) % (10 ** 8))
    return {
        "id": doc_id,
        "content": content,
        "metadata": {
            "source_file": path.name,
            "source_path": str(rel),
            "file_type": suffix,
        },
    }


def load_all(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    从 raw 目录递归读取所有支持格式的文件，清洗后返回文档列表。
    若未传参则使用 config.settings 中的路径。
    """
    raw_dir = raw_dir or settings.paths.data_raw
    if not raw_dir.exists():
        logger.error("raw 目录不存在: %s", raw_dir)
        return []
    docs: List[Dict[str, Any]] = []
    failed: List[Tuple[Path, str]] = []
    paths = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES]
    logger.info("共发现 %s 个待处理文件", len(paths))
    for path in paths:
        try:
            one = _load_one(path, raw_dir)
            if one:
                docs.append(one)
            else:
                failed.append((path, "跳过或清洗后为空"))
        except Exception as e:
            failed.append((path, str(e)))
            logger.error("处理失败 %s: %s", path, e)
    if failed:
        logger.warning("失败汇总（共 %s 个）: %s", len(failed), [(str(p), msg) for p, msg in failed])
    return docs


def save_processed(
    docs: List[Dict[str, Any]],
    out_path: Optional[Path] = None,
) -> Path:
    """将文档列表写入 JSON。默认写入 data/processed/processed_docs.json。"""
    out_path = out_path or (settings.paths.data_processed / "processed_docs.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("已写入 %s，共 %s 条", out_path, len(docs))
    return out_path


def run(
    raw_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
) -> Path:
    """
    加载 raw 目录下所有支持文件，清洗后写入 processed 目录的 processed_docs.json。
    返回输出文件路径。
    """
    docs = load_all(raw_dir=raw_dir, processed_dir=processed_dir)
    return save_processed(docs, out_path=(processed_dir or settings.paths.data_processed) / "processed_docs.json")
