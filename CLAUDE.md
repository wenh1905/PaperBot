# PaperBot 开发规范

## 全局安全规则

### 永远不要发布敏感数据
- 永远不要将密码、API 密钥、令牌发布到 git/npm/docker。
- 在任何提交前：验证没有机密信息。

### 永远不要提交 .env 文件
- 永远不要将 `.env` 提交到 git。
- 始终验证 `.env` 是否在 `.gitignore`。

### 提交前安全检查
- 确认 `.env` 未被跟踪：`git ls-files -- .env`（应无输出）。
- 确认忽略规则生效：`git check-ignore -v .env`。
- 扫描暂存变更中的可疑密钥：`git diff --cached | rg -n "api[_-]?key|token|password|secret|sk-"`。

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
