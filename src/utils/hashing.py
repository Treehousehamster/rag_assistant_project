"""
文件哈希管理工具，用于向量数据库的增量更新
基于文件哈希判断是否需要更新，支持文件级和chunk级的增量更新
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
from dataclasses import dataclass, asdict, field
from datetime import datetime

from .io import load_json, save_json


@dataclass
class FileHashRecord:
    """文件哈希记录"""
    file_path: str
    file_hash: str
    last_modified: str
    chunk_ids: List[str] = field(default_factory=list)
    source_type: str = "file"  # file 或 chunk
    file_size: int = 0
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'FileHashRecord':
        """从字典创建"""
        return cls(**data)


class HashingManager:
    """哈希管理类，用于增量更新向量数据库"""

    def __init__(self, hash_record_path: Union[str, Path]):
        """
        初始化哈希管理器

        Args:
            hash_record_path: 哈希记录文件路径
        """
        self.hash_record_path = Path(hash_record_path)
        self.records: Dict[str, FileHashRecord] = {}  # file_path -> FileHashRecord
        self._load_records()

    def _load_records(self) -> None:
        """加载哈希记录"""
        if self.hash_record_path.exists():
            try:
                data = load_json(self.hash_record_path)
                self.records = {
                    file_path: FileHashRecord.from_dict(record_data)
                    for file_path, record_data in data.items()
                }
            except Exception as e:
                # 如果文件损坏，重新初始化
                print(f"警告: 哈希记录文件损坏，重新初始化: {e}")
                self.records = {}
        else:
            self.records = {}

    def _save_records(self) -> None:
        """保存哈希记录"""
        data = {
            file_path: record.to_dict()
            for file_path, record in self.records.items()
        }
        save_json(data, self.hash_record_path)

    def compute_file_hash(self, file_path: Union[str, Path]) -> str:
        """
        计算文件的哈希值（MD5）

        Args:
            file_path: 文件路径

        Returns:
            str: 文件哈希值
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)

        return hash_md5.hexdigest()

    def compute_content_hash(self, content: str) -> str:
        """
        计算文本内容的哈希值（MD5）

        Args:
            content: 文本内容

        Returns:
            str: 内容哈希值
        """
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    def check_file_changed(
            self,
            file_path: Union[str, Path],
            compute_hash: bool = True
    ) -> Tuple[bool, Optional[str]]:
        """
        检查文件是否发生变化

        Args:
            file_path: 文件路径
            compute_hash: 是否计算哈希（如果为False，只检查修改时间）

        Returns:
            Tuple[bool, Optional[str]]:
                - 是否变化
                - 新的哈希值（如果没有变化为None）
        """
        file_path_str = str(file_path)
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        # 检查文件是否存在记录中
        if file_path_str not in self.records:
            # 新文件
            new_hash = self.compute_file_hash(file_path) if compute_hash else None
            return True, new_hash

        record = self.records[file_path_str]

        # 检查文件大小
        current_size = file_path.stat().st_size
        if current_size != record.file_size:
            new_hash = self.compute_file_hash(file_path) if compute_hash else None
            return True, new_hash

        # 检查修改时间
        last_modified = datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
        if last_modified != record.last_modified:
            new_hash = self.compute_file_hash(file_path) if compute_hash else None
            return True, new_hash

        # 如果要求计算哈希，验证哈希值
        if compute_hash:
            current_hash = self.compute_file_hash(file_path)
            if current_hash != record.file_hash:
                return True, current_hash

        # 文件未变化
        return False, None

    def check_content_changed(self, file_path: str, content: str) -> Tuple[bool, str]:
        """
        检查内容是否发生变化

        Args:
            file_path: 文件路径标识符
            content: 文本内容

        Returns:
            Tuple[bool, str]:
                - 是否变化
                - 新的哈希值
        """
        current_hash = self.compute_content_hash(content)

        if file_path not in self.records:
            return True, current_hash

        record = self.records[file_path]
        changed = current_hash != record.file_hash
        return changed, current_hash

    def update_file_record(
            self,
            file_path: Union[str, Path],
            file_hash: str,
            chunk_ids: Optional[List[str]] = None,
            source_type: str = "file"
    ) -> None:
        """
        更新文件哈希记录

        Args:
            file_path: 文件路径
            file_hash: 文件哈希值
            chunk_ids: 相关的chunk ID列表
            source_type: 源类型 (file/chunk)
        """
        file_path = str(file_path)
        file_path_obj = Path(file_path) if Path(file_path).exists() else None

        record_data = {
            'file_path': file_path,
            'file_hash': file_hash,
            'last_modified': datetime.now().isoformat(),
            'chunk_ids': chunk_ids or [],
            'source_type': source_type,
            'updated_at': datetime.now().isoformat()
        }

        if file_path_obj and file_path_obj.exists():
            record_data['file_size'] = file_path_obj.stat().st_size
            record_data['last_modified'] = datetime.fromtimestamp(
                file_path_obj.stat().st_mtime
            ).isoformat()

        if file_path in self.records:
            # 更新现有记录
            record = self.records[file_path]
            record.file_hash = file_hash
            record.last_modified = record_data['last_modified']
            record.file_size = record_data.get('file_size', 0)
            record.chunk_ids = chunk_ids or []
            record.updated_at = datetime.now().isoformat()
        else:
            # 创建新记录
            self.records[file_path] = FileHashRecord(**record_data)

        self._save_records()

    def get_file_chunk_ids(self, file_path: Union[str, Path]) -> List[str]:
        """
        获取文件对应的chunk ID列表

        Args:
            file_path: 文件路径

        Returns:
            List[str]: chunk ID列表
        """
        file_path = str(file_path)
        if file_path in self.records:
            return self.records[file_path].chunk_ids.copy()
        return []

    def remove_file_record(self, file_path: Union[str, Path]) -> Optional[List[str]]:
        """
        移除文件记录

        Args:
            file_path: 文件路径

        Returns:
            Optional[List[str]]: 被移除的chunk ID列表（如果有）
        """
        file_path = str(file_path)
        if file_path in self.records:
            chunk_ids = self.records[file_path].chunk_ids
            del self.records[file_path]
            self._save_records()
            return chunk_ids
        return None

    def get_changed_files(self, files: List[Union[str, Path]]) -> Dict[str, Dict]:
        """
        批量检查文件变化情况

        Args:
            files: 文件路径列表

        Returns:
            Dict[str, Dict]: 文件变化情况
                {
                    'changed': {file_path: new_hash, ...},
                    'unchanged': {file_path: old_hash, ...},
                    'new': {file_path: new_hash, ...},
                    'removed': [file_path, ...]  # 记录中存在但输入文件中不存在
                }
        """
        result = {
            'changed': {},
            'unchanged': {},
            'new': {},
            'removed': set(self.records.keys())  # 初始化为所有已记录的文件
        }

        for file_path in files:
            file_path_str = str(file_path)
            result['removed'].discard(file_path_str)  # 从removed中移除，因为文件存在

            try:
                changed, new_hash = self.check_file_changed(file_path, compute_hash=True)

                if changed:
                    # 如果是新文件或已变化的文件
                    if file_path_str not in self.records:
                        result['new'][file_path_str] = new_hash
                    else:
                        result['changed'][file_path_str] = new_hash
                else:
                    # 未变化的文件
                    result['unchanged'][file_path_str] = self.records[file_path_str].file_hash

            except FileNotFoundError:
                # 文件不存在，跳过
                continue

        # 转换removed为列表
        result['removed'] = list(result['removed'])
        return result

    def batch_update_records(
            self,
            file_updates: Dict[str, Dict]
    ) -> Dict[str, List[str]]:
        """
        批量更新记录

        Args:
            file_updates: 文件更新信息
                {
                    'file_path': {
                        'file_hash': str,
                        'chunk_ids': List[str],
                        'source_type': str
                    },
                    ...
                }

        Returns:
            Dict[str, List[str]]: 需要删除的旧chunk ID
                {
                    'file_path': [chunk_id1, chunk_id2, ...],
                    ...
                }
        """
        chunks_to_remove = {}

        for file_path, update_info in file_updates.items():
            # 记录旧的chunk ID（如果有）
            if file_path in self.records:
                old_chunk_ids = self.records[file_path].chunk_ids
                if old_chunk_ids:
                    chunks_to_remove[file_path] = old_chunk_ids

            # 更新记录
            self.update_file_record(
                file_path=file_path,
                file_hash=update_info['file_hash'],
                chunk_ids=update_info.get('chunk_ids', []),
                source_type=update_info.get('source_type', 'file')
            )

        self._save_records()
        return chunks_to_remove

    def cleanup_removed_files(self, removed_files: List[str]) -> Dict[str, List[str]]:
        """
        清理已移除的文件记录

        Args:
            removed_files: 已移除的文件路径列表

        Returns:
            Dict[str, List[str]]: 需要删除的chunk ID
        """
        chunks_to_remove = {}

        for file_path in removed_files:
            if file_path in self.records:
                old_chunk_ids = self.records[file_path].chunk_ids
                if old_chunk_ids:
                    chunks_to_remove[file_path] = old_chunk_ids
                del self.records[file_path]

        self._save_records()
        return chunks_to_remove

    def get_all_chunk_ids(self) -> List[str]:
        """
        获取所有记录的chunk ID

        Returns:
            List[str]: 所有chunk ID列表
        """
        all_chunk_ids = []
        for record in self.records.values():
            all_chunk_ids.extend(record.chunk_ids)
        return all_chunk_ids

    def get_stats(self) -> Dict:
        """
        获取统计信息

        Returns:
            Dict: 统计信息
        """
        total_files = len(self.records)
        total_chunks = sum(len(record.chunk_ids) for record in self.records.values())

        by_type = {}
        for record in self.records.values():
            by_type.setdefault(record.source_type, 0)
            by_type[record.source_type] += 1

        return {
            'total_files': total_files,
            'total_chunks': total_chunks,
            'by_source_type': by_type,
            'last_updated': datetime.now().isoformat()
        }


class ChunkHashManager(HashingManager):
    """Chunk级别的哈希管理"""

    def compute_chunk_hash(self, chunk_content: str, metadata: Dict) -> str:
        """
        计算chunk的哈希值

        Args:
            chunk_content: chunk内容
            metadata: chunk元数据

        Returns:
            str: chunk哈希值
        """
        # 组合内容和关键元数据来计算哈希
        hash_data = {
            'content': chunk_content,
            'metadata_keys': sorted(metadata.keys()),
            'metadata_values': [str(metadata.get(k, '')) for k in sorted(metadata.keys())]
        }
        hash_string = json.dumps(hash_data, ensure_ascii=False, sort_keys=True)
        return self.compute_content_hash(hash_string)

    def check_chunk_changed(
            self,
            chunk_id: str,
            chunk_content: str,
            metadata: Dict
    ) -> Tuple[bool, Optional[str]]:
        """
        检查chunk是否发生变化

        Args:
            chunk_id: chunk ID
            chunk_content: chunk内容
            metadata: chunk元数据

        Returns:
            Tuple[bool, Optional[str]]:
                - 是否变化
                - 新的哈希值（如果没有变化为None）
        """
        current_hash = self.compute_chunk_hash(chunk_content, metadata)

        if chunk_id not in self.records:
            return True, current_hash

        record = self.records[chunk_id]
        changed = current_hash != record.file_hash
        return changed, current_hash

    def update_chunk_record(
            self,
            chunk_id: str,
            chunk_content: str,
            metadata: Dict,
            source_file: Optional[str] = None
    ) -> None:
        """
        更新chunk哈希记录

        Args:
            chunk_id: chunk ID
            chunk_content: chunk内容
            metadata: chunk元数据
            source_file: 源文件路径（可选）
        """
        file_hash = self.compute_chunk_hash(chunk_content, metadata)

        self.update_file_record(
            file_path=chunk_id,  # 使用chunk_id作为路径标识
            file_hash=file_hash,
            chunk_ids=[chunk_id],  # chunk记录中，chunk_ids就是自己
            source_type="chunk"
        )

        # 如果提供了源文件，也更新源文件的引用
        if source_file:
            # 这里可以扩展为维护chunk到源文件的映射
            pass
