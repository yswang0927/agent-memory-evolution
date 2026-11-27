# agent-memory-evolution

记忆与进化（参照 WorkBuddy），基于 Python 标准库实现，零第三方依赖。支持从原始对话记录中增量抽取长期记忆、维护 `MEMORY.md` 索引，并在后续对话中按预算或相关性将记忆安全注入到 LLM 请求体中。

## 核心特性

- **零外部依赖**：仅使用 Python 标准库（`urllib.request`、`json`、`pathlib`、`asyncio` 等），支持 Python 3.9+。
- **增量记忆抽取**：支持扫描 `.md` / `.markdown`、`.json`、`.jsonl`、`.txt` / `.log` 对话文件，通过 `.memory_evolution_state.json` 记录已处理消息 ID，避免重复抽取。
- **Tool-Calling 与 JSON 自动降级**：优先使用多轮工具调用（沙箱化的 `Read` / `Grep` / `Glob` / `Write` / `Edit`）更新记忆；当接口不支持函数调用时自动降级为单轮 JSON 输出模式。
- **四类结构化记忆**：自动规范化为 `user`、`feedback`、`project`、`reference` 四种类型，并自动重建 `MEMORY.md` 索引。
- **安全的上下文注入**：
  - 自动在首条 `user` 消息前插入 `<system-reminder data-role="memory">` 规则与记忆块，并带有防重复注入检测。
  - 支持 `relevant=True` 基于最后一条用户提问通过 LLM 筛选相关记忆，插入到末条 `user` 消息前。
  - 支持按 `max_chars` 或 `max_tokens` 预算进行整文件裁剪（whole-file drop）、陈旧度提醒（超过 1 天）及 `</system-reminder>` 边界标签转义。
- **同步 / 异步与 CLI**：所有核心操作均提供同步函数、`*_async` 异步封装以及命令行接口。

---

## 环境变量

CLI 与路径解析支持以下环境变量：

| 变量名 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `MEMORY_EVOLUTION_DIR` | 记忆文件存储目录 | `./memory` |
| `MEMORY_EVOLUTION_LLM_URL` | OpenAI 兼容接口地址（自动补全 `/v1/chat/completions`） | `""` |
| `MEMORY_EVOLUTION_LLM_MODEL` | 使用的模型名称 | `"auto"` |
| `MEMORY_EVOLUTION_LLM_KEY` | 接口认证密钥（Bearer Token） | `""` |

---

## Python API 使用说明

> 包内使用相对导入（包名为 `memory_evolution`），请确保将当前目录以 `memory_evolution` 名称导入或在同级目录通过包名引入。

### 1. 从对话目录增量抽取并保存记忆

```python
from memory_evolution import auto_save_memory

summary = auto_save_memory(
    data_dir="./conversations",
    llm_url="http://127.0.0.1:8001/v1",
    llm_model="auto",
    llm_key="sk-...",
    memory_dir="./memory",   # 可选，默认读取 MEMORY_EVOLUTION_DIR 或 ./memory
    max_records=5,           # 单次最多处理的对话文件数
    min_new_messages=2,      # 触发抽取的最少新消息数
    max_turns=5,             # Tool-Calling 最大轮次
    prefer_tools=True,       # False 时直接使用 JSON 降级模式
)
print(summary)
```

### 2. 读取记忆提示词块

```python
from memory_evolution import get_memory

# 获取包含记忆规范、MEMORY.md 索引及记忆正文的 <system-reminder> 文本
block = get_memory(
    memory_dir="./memory",
    max_chars=30000,         # 或使用 max_tokens=4000 进行 Token 预算控制
    include_files=True,
    wrap=True,
)
```

### 3. 将记忆注入到 LLM 请求体

```python
import json
from memory_evolution import inject_memory

# 支持 JSON 字符串、消息列表或包含 "messages" 字段的字典
payload = {
    "model": "gpt-4o",
    "messages": [
        {"role": "user", "content": "帮我重构一下数据库访问层"}
    ],
}

# 基础注入（插入到第一条 user 消息头部）
ready_json = inject_memory(payload, memory_dir="./memory")

# 结合当前提问筛选相关记忆（额外注入到最后一条 user 消息头部）
ready_json_with_relevant = inject_memory(
    payload,
    memory_dir="./memory",
    relevant=True,
    llm_url="http://127.0.0.1:8001/v1",
    llm_model="auto",
    llm_key="sk-...",
    max_tokens=4000,
)

# json.loads(ready_json_with_relevant) 可直接 POST 到 chat/completions 接口
```

### 4. 导入外部文本与清空记忆

```python
from memory_evolution import import_memory, clear_memory

# 将外部文本通过抽取流程整理为结构化记忆
import_memory(
    text="我是后端工程师，主要使用 Go 和 PostgreSQL，性能敏感服务禁用 ORM。",
    llm_url="http://127.0.0.1:8001/v1",
    llm_model="auto",
    llm_key="sk-...",
    memory_dir="./memory",
)

# 清空记忆文件、MEMORY.md 与增量状态游标
clear_memory(memory_dir="./memory")
```

### 5. 异步调用（FastAPI / asyncio）

所有核心操作均提供非阻塞异步版本（基于 `asyncio.to_thread`）：

- `auto_save_memory_async(...)`
- `get_memory_async(...)`
- `inject_memory_async(...)`
- `import_memory_async(...)`
- `clear_memory_async(...)`

---

## CLI 使用说明

通过 `python -m memory_evolution <command>` 调用（URL / Model / Key 也可通过环境变量提供）：

### `save` — 增量抽取记忆

```bash
python -m memory_evolution save \
  --data-dir ./conversations \
  --memory-dir ./memory \
  --url http://127.0.0.1:8001/v1 \
  --model auto \
  --key sk-... \
  --limit 5 \
  --min-messages 2
```

- `--no-tools`：禁用 Tool-Calling，直接使用 JSON 模式抽取。
- `--max-retries`：LLM 请求最大重试次数（默认 `3`）。

### `get` — 输出记忆文本块

```bash
python -m memory_evolution get --memory-dir ./memory --raw
```

- `--query` / `--url` / `--model` / `--key`：指定后将调用 LLM 筛选相关记忆。
- `--legacy`：使用旧版记忆提示词模板。
- `--raw`：省略外层 `<system-reminder data-role="memory">` 包裹标签。
- `--out <path>`：将结果写入文件而非标准输出。

### `inject` — 向消息 JSON 注入记忆

```bash
# 直接传入 JSON 字符串
python -m memory_evolution inject \
  --input '[{"role":"user","content":"你好"}]' \
  --memory-dir ./memory

# 从标准输入读取并启用相关性筛选
cat request.json | python -m memory_evolution inject \
  --input - \
  --memory-dir ./memory \
  --relevant \
  --url http://127.0.0.1:8001/v1 \
  --model auto \
  --key sk-... \
  --max-tokens 4000
```

- `--position {first,last}`：主记忆块插入位置（默认 `first`）。
- `--out <path>`：将注入后的 JSON 写入指定文件。

### `import` — 导入文本记忆

```bash
python -m memory_evolution import \
  --text "团队约定：所有集成测试必须连接真实数据库。" \
  --memory-dir ./memory \
  --url http://127.0.0.1:8001/v1 \
  --model auto \
  --key sk-...
```

### `clear` — 清空记忆目录

```bash
python -m memory_evolution clear --memory-dir ./memory
```

---

## 记忆目录结构

记忆目录（默认 `./memory`）由以下文件组成：

- `MEMORY.md`：所有记忆文件的单行索引，格式为 `- [name](relative_path.md) — description`。
- `.memory_evolution_state.json`：增量游标与运行历史记录（自动维护，最多保留最近 50,000 条已处理消息 ID）。
- `<topic>.md`：具体的记忆文件，统一规范化为以下 Frontmatter 格式：

```markdown
---
name: 记忆名称
description: 一句话描述，用于后续相关性检索
type: user
---

记忆正文内容...
```

其中 `type` 仅允许 `user`、`feedback`、`project`、`reference`。

---

## 测试

`tests/` 目录包含单元测试与集成测试：

- `test_parsers.py`：对话格式与 LLM JSON 输出解析测试
- `test_store_and_paths.py`：路径安全校验、跨平台文件锁、Token 估算与索引重建测试
- `test_injection.py`：标签防注入转义、预算裁剪与消息注入测试
- `test_llm_mock.py`：Mock LLM 下的沙箱工具调用与 JSON 降级抽取测试
- `test_integration_kb.py`：连接本地知识库与 DeepSeek API 的端到端集成测试
