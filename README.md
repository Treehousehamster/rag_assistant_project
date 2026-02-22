## 中文时政 RAG 助手（RAG Assistant for Chinese Politics）

一个面向中文时政资料的检索增强生成（RAG）系统，目标是：**在不依赖超大预算的前提下，让学生开发者也能搭建可用、可演示的时政问答助手**。

系统将近期的时政资料（如政府报告、政策文件、权威新闻等）构建为向量知识库，前端使用 Streamlit 提供问答界面，后端通过向量检索 + 大模型生成来返回答案。

---

## 项目特点

- **面向中文时政场景**：聚焦近一段时间的时政资料（例如最近一个月），支持按需更新知识库。
- **低成本可落地**：优先考虑学生开发者可负担的技术栈，例如本地 Embedding + 高性价比大模型 API（如 DeepSeek）。
- **离线构建，在线问答**：清晰区分“预处理构建向量库”和“在线交互问答”两个阶段，方便调试与部署。
- **模块化设计**：数据加载、文本分块、向量存储、LLM 调用、配置与提示词全部独立成模块，方便后续扩展与替换。

---

## 项目目录结构（设计阶段）

```text
rag_assistant_project/
├── config/                      # 配置相关
│   ├── __init__.py
│   ├── settings.py              # 全局配置（路径、模型名称等）
│   └── prompts.py               # 提示词模板（RAG 主提示等）
│
├── data/                        # 数据目录（需手动放入原始数据）
│   ├── raw/                     # 原始时政资料（PDF/HTML/TXT/DOCX 等）
│   ├── processed/               # 预处理后的文档级 JSON
│   ├── chunks/                  # 分块后的 JSON（用于建库）
│   └── chroma_db/               # ChromaDB 持久化向量库
│
├── src/                         # 核心源码（按模块拆分）
│   ├── __init__.py
│   ├── data_loader.py           # 模块1：多格式数据加载与清洗
│   ├── text_processor.py        # 模块2：文本分割与处理
│   ├── vector_store.py          # 模块3：向量化与 ChromaDB 操作
│   ├── llm_integration.py       # 模块4：大模型 API 调用与提示工程
│   └── utils/                   # 工具模块（IO、日志、哈希等）
│       ├── __init__.py
│       ├── io.py
│       ├── logging.py
│       ├── hashing.py
│       └── errors.py
│
├── preprocess.py                # 离线预处理入口：构建/更新向量数据库
├── app.py                       # Streamlit 应用入口：用户问答界面
├── requirements.txt             # 依赖清单（后续补充）
├── .env.example                 # 环境变量示例（如 API_KEY 等）
└── README.md                    # 项目说明（本文档）
```

> 当前仓库处于“架构搭建阶段”：文件已按模块创建为占位文件，后续会逐步补充具体实现。

---

## 系统整体流程

系统分为两个主要阶段：

- **阶段一：数据预处理与建库（离线运行，周期性/按需触发）**
  1. `src/data_loader.py`：从 `data/raw/` 读取多种格式的时政资料，并清洗为统一结构的文档级 JSON（输出到 `data/processed/`）。
  2. `src/text_processor.py`：对文档进行分段/分块，生成适合向量检索的文本片段（输出到 `data/chunks/`）。
  3. `src/vector_store.py`：对分块文本进行向量化，并写入 ChromaDB 持久化数据库（存放在 `data/chroma_db/`）。
  4. 这些步骤由根目录下的 `preprocess.py` 串联执行，**MVP 阶段采用全量重建**（后续可演进为基于哈希的增量更新）。

- **阶段二：在线问答与展示（Streamlit 应用）**
  1. `app.py` 启动 Streamlit 界面，并通过 `src/vector_store.py` 加载已存在的 ChromaDB 向量库。
  2. 用户输入问题后，`app.py` 调用 `vector_store` 的检索接口，获取若干相关文本片段及其元数据。
  3. `app.py` 将用户问题与检索结果交给 `src/llm_integration.py`，后者从 `config/prompts.py` 读取提示词模板，拼装 RAG 提示并调用大模型 API（例如 DeepSeek）。
  4. 最终答案连同引用的来源信息一起展示在 Streamlit 界面中。

---

## 技术选型（规划中，面向学生开发者）

- **大模型 API（LLM）**
  - 规划采用 **高性价比中文大模型 API**（例如 DeepSeek），用于生成最终回答。
  - 相关配置（模型名称、Base URL、环境变量名等）将集中在 `config/settings.py` 中管理。

- **向量化与向量数据库**
  - 规划采用 **本地中文 Embedding 模型**（如 bge 系列）以降低成本。
  - 向量数据库选用 **ChromaDB**，使用本地持久化模式，将数据存放在 `data/chroma_db/`。

- **前端与交互**
  - 使用 **Streamlit** 搭建简单直观的 Web 界面，方便本地演示与部署。

以上技术选型会在实际实现阶段结合资源情况（本地算力、可用 API 等）做适当微调。

---

## 环境说明

- 推荐 **Python 3.9** 及以上；项目已按 3.9 兼容性检查类型注解与语法，避免使用 3.10+ 特性（如 `X | Y` 联合类型）。

## 使用方式（规划中的典型流程）

1. **准备数据**
   - 收集最近一段时间的中文时政资料（例如：最近一个月不少于 50 份文档）。
   - 将原始文件放入 `data/raw/` 目录下（支持 PDF/HTML/TXT/DOCX 等多种格式，具体支持范围将在实现阶段明确）。

2. **配置环境**
   - 复制 `.env.example` 为 `.env`，填入大模型 API Key 等必要配置。
   - 安装依赖：后续会在 `requirements.txt` 中列出所需 Python 包（如 Streamlit、ChromaDB、Embedding 模型相关依赖等）。

3. **构建知识库（预处理阶段）**
   - 运行根目录下的 `preprocess.py`，完成：
     - 原始数据加载与清洗
     - 文本分块
     - 向量化与写入 ChromaDB
   - 完成后，将在 `data/chroma_db/` 下生成持久化向量数据库。

4. **启动问答应用（在线阶段）**
   - 运行：`streamlit run app.py`
   - 在浏览器中打开 Streamlit 界面，输入时政相关问题，系统会基于知识库进行检索并调用大模型生成回答。

> 注：上述流程是**规划的目标形态**，当前仓库仍在逐步实现中。

---

## 项目进度与规划

- ✅ 项目整体架构设计完成，目录与模块占位文件已创建。
- 🔄 当前进行的工作：
  - 开通并测试大模型 API（例如 DeepSeek）。
  - 收集近期时政资料（目标：最近一个月 ≥ 50 份文档）。
  - 设计文档 JSON 与分块 JSON 的数据结构。
  - 实现数据预处理管道与基础 RAG 问答流程。

如果你对这个方向感兴趣，欢迎一起讨论：包括**如何选取时政语料、如何设计提示词模板、以及如何在有限预算下最大化系统效果**等。

