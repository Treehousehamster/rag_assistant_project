"""
定义一些通用的异常类，比如：
数据加载异常
文本处理异常
向量存储异常
检索异常
配置异常
"""


class RAGError(Exception):
    """RAG 系统基础异常"""
    pass


class ConfigError(RAGError):
    """配置异常"""
    pass


class DataLoaderError(RAGError):
    """数据加载异常"""
    pass


class TextProcessorError(RAGError):
    """文本处理异常"""
    pass


class VectorStoreError(RAGError):
    """向量存储异常"""
    pass


class EmbeddingError(RAGError):
    """嵌入模型异常"""
    pass


class RetrievalError(RAGError):
    """检索异常"""
    pass


class ValidationError(RAGError):
    """数据验证异常"""
    pass


class FileFormatError(DataLoaderError):
    """文件格式异常"""
    pass


class ModelLoadError(EmbeddingError):
    """模型加载异常"""
    pass


class DatabaseError(RAGError):
    """数据库相关异常"""
    pass


class ChromaDBError(VectorStoreError):
    """ChromaDB 特定异常"""
    pass


class QueryError(RetrievalError):
    """查询异常"""
    pass


class APIError(RAGError):
    """API 调用异常"""
    pass


class RateLimitError(APIError):
    """API 频率限制异常"""
    pass


class NetworkError(APIError):
    """网络异常"""
    pass
