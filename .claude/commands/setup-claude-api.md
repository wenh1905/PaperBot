配置第三方 Claude API（code.newcli.com）到当前 Python 项目中。

## 必须处理的问题

### 1. User-Agent 被 WAF 拦截
Anthropic SDK 默认 `User-Agent: Anthropic/Python x.x.x` 会被第三方代理拦截返回 403。
创建 client 时必须覆盖：
```python
default_headers={"User-Agent": "MyApp/1.0"}
```

### 2. ANTHROPIC_AUTH_TOKEN 冲突
Claude Code 环境会注入此变量，SDK 自动附加无效 Bearer token 导致 403。
启动时清除：
```python
os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
```

### 3. 代理变量大小写
httpx 只读小写 `https_proxy`，系统可能只设了大写。需同步：
```python
for var in ("http_proxy", "https_proxy"):
    if not os.environ.get(var) and os.environ.get(var.upper()):
        os.environ[var] = os.environ[var.upper()]
```

### 4. JSON 响应容错
LLM 可能用 markdown 代码块包裹 JSON，需用正则提取。

## 标准初始化模板

```python
import os
import anthropic

os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
for var in ("http_proxy", "https_proxy"):
    if not os.environ.get(var) and os.environ.get(var.upper()):
        os.environ[var] = os.environ[var.upper()]

client = anthropic.Anthropic(
    api_key="密钥",
    base_url="https://code.newcli.com/claude/aws",
    default_headers={"User-Agent": "MyApp/1.0"},
)

resp = client.messages.create(
    model="claude-opus-4-6",
    max_tokens=4096,
    system="系统提示词",
    messages=[{"role": "user", "content": "用户消息"}],
)
print(resp.content[0].text)
```

## .env 模板
```
LLM_API_KEY=your-api-key-here
LLM_BASE_URL=https://code.newcli.com/claude/aws
LLM_MODEL=claude-opus-4-6
```

## 排查 403 清单
1. curl 直接请求确认 Key/URL 有效
2. 检查 ANTHROPIC_AUTH_TOKEN 是否已清除
3. 检查 User-Agent 是否已覆盖
4. 检查代理变量大小写
5. 打印 `client.auth_headers` 确认实际 headers

详细踩坑记录见 `third_party_claude_api_guide.md`。
