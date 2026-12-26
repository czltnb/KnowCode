# KnowCode

一个用 Python 写的终端 coding agent。核心骨架参考开源项目 [Pi](https://github.com/earendil-works/pi)，代码是独立的 Python 实现，并在此之上加了几样 Pi 默认没有的东西，其中最主要的是**带证据的项目记忆**。

![KnowCode 在修改文件前请求确认](docs/screenshot.svg)

## 快速开始

需要 Python 3.12+，支持 macOS 和 Linux。

```bash
git clone https://github.com/czltnb/KnowCode.git
cd KnowCode
python3.12 -m venv .venv
.venv/bin/pip install -e .
```

不配任何 key 也能先看看界面。这是离线演示模型：工具真的会执行，但回答是写死的。

```bash
.venv/bin/knowcode -m faux/demo
```

接入真实模型：

| 模型 | 凭据 | 启动参数 |
|---|---|---|
| Claude（默认 `claude-opus-5-6`） | `ant auth login`（[ant CLI](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)）或 `ANTHROPIC_API_KEY` | 不用加 |
| DeepSeek | `DEEPSEEK_API_KEY` | `-m deepseek/<模型 id>` |
| 通义千问 | `DASHSCOPE_API_KEY` | `-m qwen/<模型 id>` |
| OpenAI | `OPENAI_API_KEY` | `-m openai/<模型 id>` |
| Ollama（本地） | 无 | `-m ollama/<模型 id>` |

使用 Claude 时，若请求被安全分类器拒绝，会由服务端自动换用备用模型重试（`fallbacks: "default"`，Haiku 和自定义 `ANTHROPIC_BASE_URL` 除外）。Opus 5.6 要求账号允许 30 天数据保留。

其他 OpenAI 兼容服务写进 `~/.knowcode/config.json`：

```json
{
  "model": "mine/my-model",
  "providers": {
    "mine": { "base_url": "https://example.com/v1", "api_key_env": "MY_KEY", "context_window": 128000 }
  }
}
```

## 亮点

### 1. 知识账本：会自己发现过期的记忆

常见的 agent 记忆有个问题：代码改了，记忆没改，模型却照样相信。KnowCode 要求每条知识都附上证据（文件和行号），并记下那几行代码的指纹，每次读取时重新核对：

| 状态 | 含义 |
|---|---|
| `fresh` | 证据原样还在 |
| `moved` | 代码换了位置但内容没变，行号自动更新 |
| `stale` | 证据变了或没了，提醒模型重新确认 |

模型用 `remember` 记录、用 `recall` 查询，你用 `/know` 查看。账本是项目里的 `.knowcode/knowledge.jsonl`，可以提交到 git 和团队共享。指纹只能说明代码没变，不能证明当初的结论是对的。

用 Flask、Click、HTTPX 的历史版本评测 1,192 条知识：664 条变更全部识别，528 条未变更的保留了 517 条（97.9%）。方法和局限见 [benchmarks](benchmarks/README.md)。

### 2. 时光机：文件和对话一起撤销

`/undo` 撤销最近一次提问：被 `write`、`edit` 改过的文件恢复原样，对话回到提问之前，提问文字回到输入框。文件之后若被别的程序改过，会先问你，不会直接覆盖。`bash` 命令造成的改动不在撤销范围内。

### 3. 验证闭环：说「做完了」要有依据

```bash
knowcode --verify "pytest -q"
```

模型改过文件并声称完成时，自动运行这条命令；失败就把输出送回去让它继续修，默认最多 3 轮。

### 4. 权限闸门

| 模式 | 行为 |
|---|---|
| `plan` | 只读，任何修改都拒绝 |
| `ask`（默认） | 改文件、跑命令前询问，简单的只读命令除外 |
| `edit` | 项目内改文件不问，命令仍然询问 |
| `auto` | 只问危险命令、受保护路径和可能含密钥的文件 |

`Ctrl+G` 切换。切换模式不改变发给模型的工具列表，因此不会让提示词缓存失效。

**这不是沙箱**：命令一旦获准，就有你当前用户的全部权限。处理不可信的代码请放进容器。

### 5. 代码地图和只读子 agent

- `codemap` 列出各文件的类和函数，被引用最多的文件排在前面，适合快速了解陌生仓库。
- `explore` 另开一个干净的上下文去做大范围调研，只带回结论；可以并行多个。

## 使用

| 按键 | 作用 |
|---|---|
| `Enter` | 发送；运行中则为插话，当前这批工具跑完后送达 |
| `Alt+Enter` | 排队，当前任务全部做完再送达 |
| `Ctrl+J` | 换行 |
| `Esc` | 打断 |
| `Shift+Tab` / `Ctrl+G` | 切换思考强度 / 权限模式 |
| `Ctrl+O` | 完整显示最近一次工具输出 |
| `@文件` / `!命令` | 插入路径 / 直接运行命令并把输出给模型（`!!` 则不给） |

常用命令：`/model` `/undo` `/tree`（跳到会话任意位置重新分支）`/resume` `/compact` `/know` `/verify` `/help`。

脚本和集成：

```bash
knowcode -p "解释 main.py"                 # 只输出最终回答
git diff | knowcode -p "审查这个改动"
knowcode --json -p "……"                    # 每行一个事件
knowcode --rpc                             # JSONL 双向通信，协议见 knowcode/modes/rpc.py
```

非交互模式没有人可以确认，需要确认的操作会被拒绝；要让它改文件，请加 `--mode edit` 或 `--mode auto`。

### 自定义

放在 `~/.knowcode/`（全局）或 `<项目>/.knowcode/`（项目）下：

- `skills/<名字>/SKILL.md`：技能，按需加载
- `prompts/<名字>.md`：提示词模板，用 `/<名字> 参数` 调用
- `extensions/<名字>.py`：扩展，可以加工具、加命令、拦截工具调用，写法见 [`knowcode/extensions.py`](knowcode/extensions.py)
- `config.json`：`model`、`effort`、`verify`、`verify_rounds`；全局配置还支持 `mode`、`auto_compact`、`providers`

项目里的说明文件（`AGENTS.md` / `CLAUDE.md`）、技能、扩展和配置来自仓库作者，因此只有你信任该目录后才会加载。

## 架构

```
cli ─┬─ tui        终端界面
     ├─ print      一次性输出
     └─ rpc        供其他程序嵌入
          │  事件 ↑   调用 ↓
       runtime.Agent     把下面这些接在一起
          ├─ agent/loop        Agent 循环
          ├─ providers/        Claude / OpenAI 兼容 / 假模型
          ├─ tools/            read write edit bash grep find ls codemap
          ├─ session           会话树（JSONL）
          ├─ compaction        上下文压缩
          ├─ permissions       权限闸门
          ├─ checkpoints       时光机
          └─ knowledge         知识账本
```

建议从 [`knowcode/agent/loop.py`](knowcode/agent/loop.py) 开始读，再看 [`knowcode/runtime.py`](knowcode/runtime.py)。

### 几个关键设计

**两层循环。** 内层是「模型 → 工具 → 插话 → 模型」，外层处理排队的任务。验证闭环就是借外层实现的：检查失败等于多了一条排队消息，循环本身不用改。

**工具并行，结果有序。** 一批调用先逐个校验参数和权限，再并行执行，最后按原顺序写回。同一个文件的写入会排队，`edit` 并发也不会互相覆盖。

**任何情况下会话都合法。** 每个工具调用必须恰好有一条结果，否则下次请求会被 API 拒绝。出错、打断、输出被截断时循环都会补齐；进程被强制结束的情况，在重新打开会话时补齐。

**会话是一棵只追加的树。** 回到过去只是移动指针，旧分支不会丢；压缩也只是追加一条记录。

**前缀不变。** 系统提示词和工具列表在会话内固定，消息只追加。这既是为了命中缓存，也因为 Claude 的 thinking 块与前文绑定，改了前文再回传会被拒绝。压缩等确实要换掉前文的场合，会去掉受影响的 thinking。

## 与 Pi 的关系

| 来自 Pi 的设计 | KnowCode 新增 |
|---|---|
| 两层循环、插话与排队 | 知识账本 |
| 工具并行与同文件写入串行 | 时光机 |
| 会话树、上下文压缩 | 验证闭环 |
| 扩展、技能、提示词模板 | 权限闸门、敏感文件保护 |
| 终端界面的布局、配色和按键 | `codemap`、`explore` |

Pi 的功能多得多，例如图片输入、更多厂商和登录方式、主题与扩展包，KnowCode 都没有。Pi 采用 MIT 许可证，版权声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。KnowCode 与 Pi 官方无关。

## 开发

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
.venv/bin/ruff check .
```

测试不访问网络：Agent 行为用脚本化的假模型驱动，接口报文用官方 SDK 对着本地假服务验证，界面在真实伪终端里运行后检查屏幕内容。

## 已知限制

- 不支持 Windows 和图片输入。
- 费用按内置价目表估算；自定义模型不显示费用。
- token 数在收到模型的真实用量之前是估算值。
- `codemap` 的引用次数按名字统计，同名符号会有误差。

## 许可证

[MIT](LICENSE)
