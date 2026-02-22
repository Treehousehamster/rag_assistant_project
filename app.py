"""
Streamlit RAG 问答应用
基于时政知识库的问答助手
"""

import streamlit as st
from typing import List, Dict, Any

from config.settings import settings
from src import vector_store
from src.llm_integration import generate_answer, LLMIntegrationError

# 页面配置
st.set_page_config(
    page_title="时政问答助手",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_vector_store() -> bool:
    """
    初始化向量库，检查可用性

    Returns:
        bool: 向量库是否可用
    """
    try:
        # 尝试加载客户端
        client = vector_store.load_client()

        # 检查持久化目录是否存在
        persist_dir = settings.vector_store.persist_directory
        if not persist_dir.exists():
            st.error(f"向量库目录不存在: {persist_dir}")
            st.info("请先运行 `python preprocess.py` 构建知识库")
            return False

        # 尝试获取集合信息（验证向量库可访问）
        collection_name = settings.vector_store.collection_name
        coll = client.get_collection(name=collection_name)

        doc_count = coll.count()
        if doc_count == 0:
            st.warning(f"向量库 '{collection_name}' 中没有文档，请重新构建知识库")
            return False

        st.sidebar.success(f"✅ 知识库已加载 (共 {doc_count} 个文档块)")
        return True

    except Exception as e:
        st.error(f"向量库初始化失败: {str(e)}")
        st.info("请检查向量库配置或重新运行 `python preprocess.py`")
        return False


def check_llm_config() -> bool:
    """检查 LLM 配置"""
    if not settings.llm.api_key:
        st.sidebar.warning("⚠️ LLM API 密钥未配置")
        st.sidebar.info("请在 `.env` 文件中设置 `BAILIAN_API_KEY`")
        return False
    return True


def display_retrieved_contexts(contexts: List[Dict[str, Any]]) -> None:
    """
    显示检索到的参考文档

    Args:
        contexts: vector_store.search() 返回的文档列表
    """
    with st.expander("📄 查看检索参考", expanded=False):
        if not contexts:
            st.write("未检索到相关文档")
            return

        for i, ctx in enumerate(contexts, 1):
            score = ctx.get("score", 0)
            content = ctx.get("content", "").strip()
            metadata = ctx.get("metadata", {})

            # 创建列布局：左侧显示内容和元数据，右侧显示分数
            col1, col2 = st.columns([0.9, 0.1])

            with col1:
                st.markdown(f"**参考片段 #{i}**")
                if metadata:
                    source = metadata.get("source", "未知")
                    st.caption(f"来源: {source}")
                st.text_area(
                    label="内容",
                    value=content,
                    height=120,
                    key=f"context_{i}",
                    disabled=True,
                    label_visibility="collapsed"
                )

            with col2:
                st.metric(label="相关性", value=f"{score:.3f}")

            st.divider()


def main():
    """主应用逻辑"""
    # 标题和说明
    st.title("📚 时政问答助手")
    st.markdown("基于本地时政知识库的智能问答系统")

    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 配置")

        # 检索参数
        st.subheader("检索设置")
        top_k = st.slider(
            "检索文档数量 (top_k)",
            min_value=3,
            max_value=10,
            value=min(settings.reranker.vector_top_k, 10),
            help="向量检索阶段获取的文档数量"
        )

        use_rerank = st.checkbox(
            "启用重排序 (Reranker)",
            value=True,
            help="使用语义重排序提升结果相关性"
        )

        st.divider()

        # 模型信息
        st.subheader("模型信息")
        st.text(f"LLM: {settings.llm.model_name}")
        st.text(f"Embedding: {settings.embedding.model_name}")
        if use_rerank:
            st.text(f"Reranker: {settings.reranker.model_name}")

        st.divider()

        # 系统状态
        st.subheader("系统状态")
        vector_store_ready = initialize_vector_store()
        llm_configured = check_llm_config()

        if vector_store_ready and llm_configured:
            st.success("✅ 系统就绪")
        else:
            st.error("❌ 系统未就绪")

    # 主界面
    st.header("💬 提问")

    # 问题输入
    question = st.text_area(
        "请输入您的问题：",
        placeholder="例如：什么是中国式现代化？",
        height=100,
        key="question_input"
    )

    # 提问按钮
    col1, col2, col3 = st.columns([1, 1, 6])
    with col1:
        submit_button = st.button("🔍 提问", type="primary", use_container_width=True)
    with col2:
        clear_button = st.button("🗑️ 清除", use_container_width=True)

    if clear_button:
        st.rerun()

    # 处理提问
    if submit_button and question:
        if not vector_store_ready:
            st.error("请先初始化知识库")
            return

        if not llm_configured:
            st.error("请先配置 LLM API 密钥")
            return

        # 显示加载状态
        with st.spinner("正在检索相关文档..."):
            try:
                # 1. 检索相关文档
                contexts = vector_store.search(
                    query=question,
                    n_results=top_k,
                    use_rerank=use_rerank
                )

                if not contexts:
                    st.warning("未检索到相关文档，请尝试其他问题")
                    return

                # 2. 构建上下文字符串
                context_texts = []
                for i, ctx in enumerate(contexts, 1):
                    content = ctx.get("content", "").strip()
                    if content:
                        context_texts.append(f"【参考片段{i}】\n{content}")

                combined_context = "\n\n".join(context_texts)

                # 显示检索到的文档
                display_retrieved_contexts(contexts)

                # 3. 生成答案
                st.header("🤖 回答")
                with st.spinner("正在生成回答..."):
                    try:
                        # 使用流式输出
                        answer_stream = generate_answer(
                            question=question,
                            context=combined_context,
                            stream=True
                        )

                        # 流式显示答案
                        answer_container = st.empty()
                        full_answer = ""
                        for chunk in answer_stream:
                            full_answer += chunk
                            answer_container.markdown(full_answer)

                    except LLMIntegrationError as e:
                        st.error(f"生成回答时出错: {str(e)}")

            except Exception as e:
                st.error(f"检索过程出错: {str(e)}")

    elif submit_button and not question:
        st.warning("请输入问题")

    # 页脚
    st.divider()
    st.caption(
        f"系统配置 | 向量库: {settings.vector_store.collection_name} | "
        f"模型: {settings.llm.model_name}"
    )


if __name__ == "__main__":
    main()
