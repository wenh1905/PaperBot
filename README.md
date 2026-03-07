# PaperBot

基于 LLM 的自动化科学文献调研 Agent。输入一个研究问题，PaperBot 会自动检索文献、提取知识、反思规划，最终生成一篇带引用的中文学术综述报告。

## 工作流程

```
用户输入研究问题
       │
       ▼
┌─────────────────────────────────┐
│  循环（最多 N 轮迭代）          │
│                                 │
│  1. 检索：Semantic Scholar API  │
│  2. 提取：LLM 摘要 → 知识点    │
│  3. 存储：ChromaDB 向量库       │
│  4. 反思：LLM 判断是否足够      │
│     ├─ 不够 → 生成新检索词      │
│     └─ 足够 → 跳出循环          │
└─────────────────────────────────┘
       │
       ▼
  生成中文综述报告（带 DOI 引用）
```

## 项目结构

```
PaperBot/
├── main.py                        # ResearchAgent 主循环入口
├── requirements.txt
├── .env.example                   # 环境变量模板
├── run_e2e.py                     # 端到端测试脚本
├── src/
│   ├── schemas/models.py          # Pydantic 数据模型
│   ├── tools/retriever.py         # Semantic Scholar 文献检索 + PDF 全文提取
│   ├── memory/vector_store.py     # ChromaDB 向量知识库
│   └── core/
│       ├── config.py              # 统一配置加载
│       ├── llm_client.py          # LLM 调用基类（Claude / OpenAI）
│       ├── reasoning.py           # LLM 知识提取 + 反思规划
│       └── report_generator.py    # 中文综述报告生成
└── tests/                         # 53 个测试用例，全量 mock
```

## 模块说明

### 数据模型 (`src/schemas/models.py`)

使用 Pydantic v2 定义三个核心类型：

- **PaperMetadata** — 论文元数据（标题、作者、DOI、摘要、年份、被引次数、PDF 链接）
- **ExtractedKnowledge** — 从论文中提取的结构化知识（核心发现、实验方法、局限性）
- **AgentState** — Agent 运行时状态，贯穿整个调研循环

### 文献检索 (`src/tools/retriever.py`)

`SemanticScholarRetriever` 封装 Semantic Scholar Graph API，调用 `/paper/search` 端点。自动过滤缺少 DOI、标题、摘要或年份的条目，返回干净的 `PaperMetadata` 列表。支持 PDF 下载和全文提取（pymupdf）。

### 向量知识库 (`src/memory/vector_store.py`)

`KnowledgeBase` 封装 ChromaDB。`add_knowledge()` 将每条核心发现作为独立文档存入，以 DOI 为 metadata；`query_knowledge()` 支持语义相似度检索，用于报告生成时召回相关知识点。

### LLM 推理 (`src/core/reasoning.py`)

`LiteratureAnalyzer` 支持 Claude（Anthropic SDK）和 OpenAI 双后端，通过 `BaseLLMClient` 基类统一调用：

- `summarize_paper()` — 要求 LLM 以严格 JSON 格式输出核心发现、实验方法和局限性，经 Pydantic 校验后返回 `ExtractedKnowledge`
- `reflect_and_plan()` — 将当前已有知识汇总给 LLM，判断是否足以回答初始问题；未解决则生成下一轮检索词

### 报告生成 (`src/core/report_generator.py`)

`DraftingModule` 汇总 AgentState 中的知识点并查询向量库补充上下文，调用 LLM 生成包含三个章节的中文综述：

1. **研究背景**
2. **核心发现与机制**
3. **结论与展望**

正文中所有观点均标注 `[DOI: xxx]` 出处。

## 快速开始

### 1. 安装依赖

```bash
git clone https://github.com/wenh1905/PaperBot.git
cd PaperBot
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 API Key：

```env
LLM_PROVIDER=claude
CLAUDE_API_KEY=sk-ant-xxxxxxxxxxxxxxxx
CLAUDE_BASE_URL=
CLAUDE_MODEL=claude-sonnet-4-20250514
```

切换到 OpenAI 兼容第三方 API：

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx
OPENAI_BASE_URL=https://your-openai-compatible-endpoint
OPENAI_MODEL=gpt-4o-mini
```

也支持用 `LLM_API_KEY / LLM_BASE_URL / LLM_MODEL` 作为通用兜底配置。

### 3. 使用示例

```python
import logging
from main import ResearchAgent
from src.tools.retriever import SemanticScholarRetriever
from src.core.reasoning import LiteratureAnalyzer
from src.core.report_generator import DraftingModule
from src.memory.vector_store import KnowledgeBase

logging.basicConfig(level=logging.INFO)

# 初始化各模块（API 配置自动从 .env 加载）
retriever = SemanticScholarRetriever()
analyzer = LiteratureAnalyzer()
kb = KnowledgeBase()
drafter = DraftingModule()
```

```python
# 运行调研循环
agent = ResearchAgent(retriever, analyzer, kb)
state = agent.run("钙钛矿瞬态吸收光谱超快动力学机制", max_iterations=3)

# 生成综述报告
report = drafter.generate_report(state, kb)
print(report)
```

### 4. 运行测试

```bash
pytest tests/ -v
```

测试用例均通过 mock 实现，无需网络连接和 API Key。当前共 53 个测试。

## 技术栈

| 组件 | 技术 |
|------|------|
| 数据模型 | Pydantic v2 |
| 文献检索 | Semantic Scholar Graph API |
| 向量存储 | ChromaDB |
| LLM 调用 | Anthropic SDK + OpenAI SDK（可切换） |
| 测试 | pytest + unittest.mock |
