# PaperBot 开发规范

## TDD 开发流程
- 所有模块必须先在 `tests/` 目录下编写 pytest 用例，测试通过后再提交实现代码。

## 代码质量
- 所有函数必须有完整的 Type Hints（参数与返回值）。
- 代码风格要求高内聚低耦合，每个模块职责单一。
- 禁止裸 `except`，必须捕获具体异常类型。

## 项目结构
- `src/schemas/` — 数据模型（Pydantic）
- `src/tools/` — 外部工具调用（搜索、下载、解析）
- `src/memory/` — 向量存储与检索
- `src/core/` — Agent 核心逻辑
- `src/prompts/` — Prompt 模板
- `tests/` — 测试用例
- `data/` — 运行时数据存储
