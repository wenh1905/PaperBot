# 第三方 Claude API 调用指南

本项目使用第三方 Claude API 代理服务（`code.newcli.com`），而非 Anthropic 官方 API 直连。
在接入过程中遇到了多个坑点，本文档记录完整的调用方式和注意事项。

## 环境变量配置

在 `.env` 文件中配置以下变量：

```env
LLM_API_KEY="sk-ant-oat01-你的密钥"
LLM_BASE_URL=https://code.newcli.com/claude/aws
LLM_MODEL=claude-opus-4-6
```

- `LLM_API_KEY`：第三方平台提供的 API Key
- `LLM_BASE_URL`：第三方代理地址（不需要加 `/v1/messages` 后缀，SDK 会自动拼接）
- `LLM_MODEL`：模型名称

## 使用 Anthropic 官方 Python SDK

```python
import anthropic

client = anthropic.Anthropic(
    api_key="你的密钥",
    base_url="https://code.newcli.com/claude/aws",
    default_headers={"User-Agent": "PaperBot/1.0"},  # 必须覆盖
)

resp = client.messages.create(
    model="claude-opus-4-6",
    max_tokens=4096,
    system="你是一个助手。",
    messages=[{"role": "user", "content": "你好"}],
    temperature=0.2,
)
print(resp.content[0].text)
```

## 踩坑记录与解决方案

### 坑 1：User-Agent 被拦截（403 Forbidden）

**现象**：SDK 调用返回 `403 Forbidden: Your request was blocked`，但用 curl 相同参数请求返回 200。

**原因**：Anthropic Python SDK 默认发送 `User-Agent: Anthropic/Python 0.84.0`，第三方代理的 WAF/防火墙规则拦截了包含 `Anthropic` 字样的 User-Agent。

**解决**：创建 client 时通过 `default_headers` 覆盖 User-Agent：

```python
client = anthropic.Anthropic(
    api_key=api_key,
    base_url=base_url,
    default_headers={"User-Agent": "PaperBot/1.0"},
)
```

### 坑 2：ANTHROPIC_AUTH_TOKEN 环境变量冲突

**现象**：即使传入了正确的 `api_key`，SDK 仍然附加一个无效的 `Authorization: Bearer` header，导致 403。

**原因**：在 Claude Code（CLI 工具）环境中运行 Python 脚本时，Claude Code 会注入 `ANTHROPIC_AUTH_TOKEN` 环境变量（它自己的 session token）。Anthropic SDK 会自动读取该变量并作为 Bearer token 发送，而第三方 API 不认这个 token。

**解决**：在程序启动时清除该环境变量：

```python
import os
os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
```

本项目在 `src/core/config.py` 模块加载时执行此操作。

### 坑 3：httpx 代理变量大小写问题

**现象**：curl 能正常走代理访问 API，但 Python SDK 连接超时或被拒绝。

**原因**：系统设置的代理环境变量是大写的 `HTTPS_PROXY` / `HTTP_PROXY`，但 Anthropic SDK 底层的 httpx 库只读取小写的 `https_proxy` / `http_proxy`。curl 两种大小写都读。

**解决**：在程序启动时同步大写到小写：

```python
for var in ("http_proxy", "https_proxy"):
    if not os.environ.get(var) and os.environ.get(var.upper()):
        os.environ[var] = os.environ[var.upper()]
```

### 坑 4：LLM 返回非纯 JSON 响应

**现象**：`json.loads()` 解析 LLM 响应失败，报 `JSONDecodeError`。

**原因**：即使 system prompt 要求只输出 JSON，LLM 有时仍会在 JSON 前后包裹 markdown 代码块（` ```json ... ``` `）或添加说明文字。

**解决**：实现一个容错的 JSON 提取方法：

```python
import re, json

def extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 尝试从 ```json ... ``` 中提取
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    # 最后尝试匹配第一个 { ... }
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError(f"No JSON found: {text[:200]}")
```

## 完整的初始化模板

```python
import os
import anthropic

# 1. 清除 Claude Code 注入的 token
os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 2. 同步代理变量
for var in ("http_proxy", "https_proxy"):
    if not os.environ.get(var) and os.environ.get(var.upper()):
        os.environ[var] = os.environ[var.upper()]

# 3. 创建 client（覆盖 User-Agent）
client = anthropic.Anthropic(
    api_key="你的密钥",
    base_url="https://code.newcli.com/claude/aws",
    default_headers={"User-Agent": "MyApp/1.0"},
)

# 4. 调用（注意 system 是独立参数，不在 messages 里）
resp = client.messages.create(
    model="claude-opus-4-6",
    max_tokens=4096,
    system="系统提示词",
    messages=[{"role": "user", "content": "用户消息"}],
)
print(resp.content[0].text)
```

## 与 OpenAI SDK 的区别

| 项目 | OpenAI SDK | Anthropic SDK |
|------|-----------|---------------|
| 包名 | `openai` | `anthropic` |
| Client | `OpenAI(api_key=, base_url=)` | `Anthropic(api_key=, base_url=)` |
| 调用方法 | `client.chat.completions.create()` | `client.messages.create()` |
| system prompt | 放在 messages 数组里 `{"role": "system"}` | 独立的 `system=` 参数 |
| 必填参数 | `model`, `messages` | `model`, `max_tokens`, `messages` |
| 响应取值 | `resp.choices[0].message.content` | `resp.content[0].text` |
| 认证 header | `Authorization: Bearer` | `X-Api-Key` |

## 排查清单

遇到 403 时按以下顺序排查：

1. 用 curl 直接请求确认 API Key 和 URL 是否有效
2. 检查是否有 `ANTHROPIC_AUTH_TOKEN` 环境变量干扰
3. 检查 User-Agent 是否被覆盖为非 `Anthropic/Python` 的值
4. 检查代理环境变量大小写是否匹配
5. 打印 `client.auth_headers` 和 `client.default_headers` 确认实际发送的 headers
