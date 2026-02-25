"""
提供一些常用的IO操作，比如：
读取各种格式的文件（txt, pdf, docx, md等）
写入文件
检查文件路径
读取配置文件（如yaml, json）
以后项目简化代码，比如dataloder时可以调用该文件的工具函数
"""
import json
import yaml
import pickle
import pandas as pd
from pathlib import Path
from typing import Any, List, Union, Optional
from functools import wraps
import hashlib
import tempfile
import shutil

from .errors import FileFormatError, ValidationError


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    确保目录存在，如果不存在则创建

    Args:
        path: 目录路径

    Returns:
        Path: 确保存在的目录路径对象
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_read(path: Union[str, Path], encoding: str = 'utf-8') -> str:
    """
    安全读取文本文件

    Args:
        path: 文件路径
        encoding: 文件编码

    Returns:
        str: 文件内容

    Raises:
        FileNotFoundError: 文件不存在
        UnicodeDecodeError: 编码错误
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    with open(path, 'r', encoding=encoding) as f:
        return f.read()


def safe_write(content: str, path: Union[str, Path], encoding: str = 'utf-8') -> Path:
    """
    安全写入文本文件

    Args:
        content: 要写入的内容
        path: 文件路径
        encoding: 文件编码

    Returns:
        Path: 写入的文件路径
    """
    path = Path(path)
    ensure_dir(path.parent)

    # 写入临时文件再移动，避免写入过程中程序崩溃导致文件损坏
    with tempfile.NamedTemporaryFile(mode='w', encoding=encoding,
                                     delete=False, dir=path.parent) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    # 移动临时文件到目标位置
    shutil.move(str(tmp_path), str(path))
    return path


def load_json(path: Union[str, Path], encoding: str = 'utf-8') -> Any:
    """
    加载 JSON 文件

    Args:
        path: JSON 文件路径
        encoding: 文件编码

    Returns:
        Any: 解析后的 JSON 数据
    """
    content = safe_read(path, encoding)
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        raise FileFormatError(f"JSON 文件格式错误: {path}") from e


def save_json(data: Any, path: Union[str, Path],
              indent: int = 2, encoding: str = 'utf-8',
              ensure_ascii: bool = False) -> Path:
    """
    保存数据为 JSON 文件

    Args:
        data: 要保存的数据
        path: 保存路径
        indent: 缩进空格数
        encoding: 文件编码
        ensure_ascii: 是否确保 ASCII 编码

    Returns:
        Path: 保存的文件路径
    """
    content = json.dumps(data, indent=indent, ensure_ascii=ensure_ascii,
                         default=str)  # 处理不可序列化的对象
    return safe_write(content, path, encoding)


def load_yaml(path: Union[str, Path], encoding: str = 'utf-8') -> Any:
    """
    加载 YAML 文件

    Args:
        path: YAML 文件路径
        encoding: 文件编码

    Returns:
        Any: 解析后的 YAML 数据
    """
    content = safe_read(path, encoding)
    try:
        return yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise FileFormatError(f"YAML 文件格式错误: {path}") from e


def save_yaml(data: Any, path: Union[str, Path],
              encoding: str = 'utf-8',
              default_flow_style: bool = False) -> Path:
    """
    保存数据为 YAML 文件

    Args:
        data: 要保存的数据
        path: 保存路径
        encoding: 文件编码
        default_flow_style: YAML 流式风格

    Returns:
        Path: 保存的文件路径
    """
    content = yaml.dump(data, default_flow_style=default_flow_style,
                        allow_unicode=True, sort_keys=False)
    return safe_write(content, path, encoding)


def load_pickle(path: Union[str, Path]) -> Any:
    """
    加载 pickle 文件

    Args:
        path: pickle 文件路径

    Returns:
        Any: 加载的数据

    Warning:
        注意 pickle 文件的安全风险，只加载可信来源的文件
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    with open(path, 'rb') as f:
        return pickle.load(f)


def save_pickle(data: Any, path: Union[str, Path]) -> Path:
    """
    保存数据为 pickle 文件

    Args:
        data: 要保存的数据
        path: 保存路径

    Returns:
        Path: 保存的文件路径
    """
    path = Path(path)
    ensure_dir(path.parent)

    with tempfile.NamedTemporaryFile(mode='wb', delete=False,
                                     dir=path.parent) as tmp:
        pickle.dump(data, tmp, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path = Path(tmp.name)

    shutil.move(str(tmp_path), str(path))
    return path


def load_csv(path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """
    加载 CSV 文件

    Args:
        path: CSV 文件路径
        **kwargs: 传递给 pandas.read_csv 的参数

    Returns:
        pd.DataFrame: 加载的数据框
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        raise FileFormatError(f"CSV 文件读取错误: {path}") from e


def save_csv(df: pd.DataFrame, path: Union[str, Path], **kwargs) -> Path:
    """
    保存 DataFrame 为 CSV 文件

    Args:
        df: 要保存的 DataFrame
        path: 保存路径
        **kwargs: 传递给 pandas.to_csv 的参数

    Returns:
        Path: 保存的文件路径
    """
    path = Path(path)
    ensure_dir(path.parent)

    # 写入临时文件再移动
    with tempfile.NamedTemporaryFile(mode='w', delete=False,
                                     dir=path.parent) as tmp:
        df.to_csv(tmp, **kwargs)
        tmp_path = Path(tmp.name)

    shutil.move(str(tmp_path), str(path))
    return path


def file_md5(path: Union[str, Path]) -> str:
    """
    计算文件的 MD5 哈希值

    Args:
        path: 文件路径

    Returns:
        str: MD5 哈希值
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    hash_md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)

    return hash_md5.hexdigest()


def backup_file(path: Union[str, Path], backup_suffix: str = '.bak') -> Optional[Path]:
    """
    备份文件

    Args:
        path: 要备份的文件路径
        backup_suffix: 备份文件后缀

    Returns:
        Optional[Path]: 备份文件路径，如果原文件不存在则返回 None
    """
    path = Path(path)
    if not path.exists():
        return None

    backup_path = path.with_suffix(path.suffix + backup_suffix)

    # 如果备份文件已存在，则删除
    if backup_path.exists():
        backup_path.unlink()

    shutil.copy2(str(path), str(backup_path))
    return backup_path


def recursive_glob(directory: Union[str, Path],
                   pattern: str = '*',
                   extensions: Optional[List[str]] = None) -> List[Path]:
    """
    递归查找匹配的文件

    Args:
        directory: 根目录
        pattern: 匹配模式
        extensions: 文件扩展名过滤列表

    Returns:
        List[Path]: 匹配的文件路径列表
    """
    directory = Path(directory)
    if not directory.exists():
        return []

    files = []
    for file_path in directory.rglob(pattern):
        if file_path.is_file():
            if extensions is None or file_path.suffix.lower() in extensions:
                files.append(file_path)

    return files


def validate_file_path(path: Union[str, Path],
                       must_exist: bool = False,
                       extension: Optional[str] = None) -> Path:
    """
    验证文件路径

    Args:
        path: 文件路径
        must_exist: 是否必须存在
        extension: 期望的文件扩展名

    Returns:
        Path: 验证后的 Path 对象

    Raises:
        FileNotFoundError: 文件必须存在但不存在
        ValidationError: 扩展名不匹配
    """
    path = Path(path)

    if must_exist and not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")

    if extension is not None:
        if not path.suffix.lower() == extension.lower():
            raise ValidationError(f"文件扩展名必须是 {extension}: {path}")

    return path


def with_io_error_handling(func):
    """
    IO 错误处理装饰器

    Usage:
        @with_io_error_handling
        def read_some_file(path):
            return safe_read(path)
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"文件未找到: {e}")
        except PermissionError as e:
            raise PermissionError(f"文件权限错误: {e}")
        except (json.JSONDecodeError, yaml.YAMLError) as e:
            raise FileFormatError(f"文件格式错误: {e}")
        except Exception as e:
            raise IOError(f"IO 操作失败: {e}")

    return wrapper
