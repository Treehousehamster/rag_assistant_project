"""
大语言模型集成模块
处理与 OpenAI 兼容 API 的交互，特别适配阿里云百炼平台
"""

from typing import Union, Iterator
from openai import OpenAI
from openai.types.chat import ChatCompletionChunk

from config.settings import settings
from config.prompts import RAG_SYSTEM_PROMPT, build_rag_user_prompt


class LLMIntegrationError(Exception):
    """LLM 集成相关异常"""
    pass


def _validate_config() -> None:
    """验证 LLM 配置是否完整"""
    if not settings.llm.api_key:
        raise ValueError(
            "LLM API 密钥未配置。请在 .env 文件中设置 BAILIAN_API_KEY 环境变量，"
            "或直接在 config/settings.py 中配置。"
        )

    if not settings.llm.model_name:
        raise ValueError("LLM 模型名称未配置。请在配置中设置 model_name。")


def _create_openai_client() -> OpenAI:
    """创建并返回配置好的 OpenAI 兼容客户端"""
    _validate_config()

    return OpenAI(
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url,
    )


def generate_answer(
        question: str,
        context: str,
        stream: bool = False
) -> Union[str, Iterator[str]]:
    """
    基于检索到的上下文生成答案

    Args:
        question: 用户问题
        context: 检索到的相关文本上下文
        stream: 是否使用流式输出

    Returns:
        如果 stream=False: 返回完整的答案字符串
        如果 stream=True: 返回逐块生成答案的迭代器

    Raises:
        LLMIntegrationError: LLM API 调用失败时抛出
        ValueError: 配置不完整时抛出
    """
    # 构建消息
    messages = [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": build_rag_user_prompt(question, context)}
    ]

    # 创建客户端
    client = _create_openai_client()

    try:
        response = client.chat.completions.create(
            model=settings.llm.model_name,
            messages=messages,
            stream=stream,
            temperature=0.3,  # 较低温度以获得更确定的回答
            max_tokens=1500,  # 控制回答长度
        )

        if stream:
            # 返回流式输出的生成器
            def _stream_generator() -> Iterator[str]:
                for chunk in response:
                    if isinstance(chunk, ChatCompletionChunk):
                        content = chunk.choices[0].delta.content
                        if content:
                            yield content

            return _stream_generator()
        else:
            # 返回完整答案
            return response.choices[0].message.content

    except Exception as e:
        error_msg = f"LLM API 调用失败: {str(e)}"
        raise LLMIntegrationError(error_msg) from e
