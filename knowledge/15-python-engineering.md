# Python 工程化细节

## 类型注解与静态检查

Python 的类型注解不强制运行时检查，但能让 IDE 与 mypy/pyright 发现调用错误。公共函数与数据结构要写注解；对 `dict` 与 `list` 用泛型参数（`dict[str, float]`）。依赖第三方库且没有类型时用 `# type: ignore` 并注释原因，不要全局关闭。

## 测试策略

单元测试覆盖纯函数（切分、RRF、prompt 解析、guard 规则）；集成测试覆盖状态机与 checkpointer 的端到端流程，用假 LLM 避免真实调用；少量真实 API 测试用于验证提示词与工具调用，并加标记跳过。断言要具体：不仅断言"没有异常"，还要断言输出字段、状态字段与计数。

## 配置管理

默认值放代码，敏感值走环境变量，环境差异（模型名、base_url、数据路径）都可配置。`load_dotenv()` 只加载本地 `.env`，`.env` 必须在 `.gitignore` 中。读取配置集中在一个 `Settings` 对象，避免每个模块各自 `os.getenv`。

## HTTP 服务

FastAPI 中同步阻塞操作（模型推理、SQLite 同步调用）不要直接放在 `async def` 里阻塞事件循环；可以放线程池（同步 `def` 路由会自动在线程池执行）或 `asyncio.to_thread`。流式响应用 `StreamingResponse`，每个事件按 SSE 格式 `event: ...\ndata: ...\n\n` 输出，并设 `media_type="text/event-stream"`。

## 可复现性

记录依赖版本（Python、torch、transformers、模型快照）；固定随机种子；保存原始输出 JSON；脚本一条命令可重跑。报告里写清硬件、是否用 GPU/CPU、线程数。数字若依赖 LLM，标明模型实际名与温度。

## 安全清单

- 不在仓库提交 `.env`、密钥、数据库文件。
- 执行不可信代码必须有隔离边界（容器/受限子进程），不能只用 AST 黑名单。
- 校验外部输入（题目、测试用例、上传文件）的 schema 与大小上限。
- 不要在日志中输出密钥或未脱敏的个人信息。
- 写 API 要有鉴权与请求体校验；上传文件限制类型与大小。

## 可观测性

每个请求一个 `thread_id` 或 trace id；节点日志带该 id；记录关键状态迁移与耗时。前端展示"正在检索/生成/判分"比长时间空白更可信。LLM 调用记录 token 数用于成本统计。
