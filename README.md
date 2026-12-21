# AI Agent 学习助教（LangGraph 显式状态机）

> 时间线说明：项目为本地迭代开发，Git 仓库历史自 2026-12 整理提交起。

面向 Python / Agent 应用开发学习者的助教系统：**LangGraph 显式状态机**建模教学行为（意图路由 → 检索/出题 → 提示分级 → 生成 → 输出保护 → 判分 → 记忆），**BGE-M3 dense + sparse 混合检索 + RRF**（`bge-reranker-v2-m3` 重排代码保留，默认关闭，原因见评测），并用确定性规则约束「分级提示防泄题」。

第一版是作者自己写的 `7.Python助教机器人_项目源码`（LangChain `initialize_agent`，160 行 `main.py`）存在 4 个真实缺陷，本项目是第二版：用 LangGraph 框架级重写。旧版源码已放入本仓库 `legacy/`（`main.py`、`build_knowledge_base.py`），缺陷回归测试 `tests/test_legacy_defects.py` 直接对它做断言，单独 clone 本仓库也能执行：

| # | 原问题 | 本项目的处理 |
|---|---|---|
| 1 | `initialize_agent` / `AgentType.OPENAI_FUNCTIONS` 在 LangChain 0.3 已弃用、1.x 移除 | 用 LangGraph `StateGraph` 显式节点与条件边 |
| 2 | `conversation_history` 全局单例，所有用户共享 | 每个 `thread_id` 一个 SQLite checkpointer；状态按线程隔离 |
| 3 | `calculate` 用 `eval()` | 移除任意表达式求值；判分在一次性受限容器里执行 |
| 4 | `ask_python_knowledge` 先 `retriever.invoke` 再 `rag_chain.invoke`，内部再次检索 | 检索只做一次；节点内只注入已检索上下文 |
| 5 | 基线切分 `chunk_size=150` + `separators=["\n"]` + `k=1` | Markdown 标题切分 + 代码块保护，chunk 512 / overlap 64（见 `app/rag/chunking.py`） |
| 6 | 知识库只有 793 字的 `Python_concept.docx` | 16 篇自写 Markdown，92 个 chunk（约 2.0 万字符），覆盖 Python/LangGraph/RAG/MCP/Prompt |

## 功能

- **显式状态机**（`app/graph.py`）：`router → {quiz_gen | retrieve | code_check | generate} → hint_policy → generate → output_guard → wait_for_answer → grade → memory_wr`；复习批次走 `router → review_prepare → Send(review_one) × N → review_summary`
- **意图**：`code_check / error_explain / concept_qa / quiz / chitchat`；`code_check` 是独立复用的子图（AST 语法 + 确定性规则 + 建议）。
- **混合检索**（`app/rag/`）：BGE-M3 dense（CLS + L2）与 sparse（`relu(sparse_linear(hidden))`、每 token 最大权重）在 numpy 上全量精确打分；RRF(k=60)；`bge-reranker-v2-m3` 重排 top20→top5 可用 `RERANK_ENABLED=1` 开启，**默认关闭**（dev 无收益、held-out 仅略升，但 CPU 均值约 28s/query，收益不稳定）。语料约 92 chunk，不上 ANN。`encoder.py` 的 sparse head 与 backbone 一起迁移到同一 device（修复 CUDA 设备不一致）。
- **多查询改写**（`app/rag/query_rewrite.py`）：**默认关闭**（设 `MULTI_QUERY_ENABLED=1` 开启）。开启后每次检索用 1 次 LLM 调用把问题改写成最多 3 个变体，原问题 + 变体分别做 dense/sparse 检索，所有排序列表用 RRF 融合；改写失败时 fail-open 只查原问题。held-out 36 题消融显示无 Recall 增益、MRR/nDCG 略降且多 1 次 LLM 调用，因此本轮按数据把默认值改为关闭；RAGAS 报告是此前在开启状态下测得的（报告内 `multi_query_enabled: true`）。
- **分级提示防泄题**：`hint_policy` 是 `hint_level` 的唯一决策点；`output_guard` 纯规则拦截 L1/L2 下 ≥3 条可执行语句的围栏代码块。作业模式/有活跃题目时 `restrict_code=True`，SSE 不向客户端发受限路径的逐 token 事件（避免 guard 前泄漏）。
- **等待型 interrupt**：独立 `wait_for_answer` 节点调用 `interrupt()`，恢复时写入 `student_answer/student_code`。`attempt_count` 规则（与代码/测试一致）：换题重置为 0；每次非基础设施失败的判分在 `grade` 里 +1；活跃题目下一条新的“还是不会/没思路”类消息在 `router` 里 +1（同一条消息不重复计）；`wait_for_answer` 不计数；`unavailable/error/infra_timeout/output_limit/protocol_error` 等基础设施失败不计数、不写入学习数据。**基础设施失败会从 `memory_wr` 回到 `wait_for_answer`**（发一条“不计入”的回复并重新挂起），用户可直接重新提交代码；`/state` 会显示新的 pending interrupt，不会出现“active_quiz 还在但图已结束、重贴代码进 code_check、/resume 409”的死路。
- **Send 并行复习**：`开始复习` 时若到期题 ≥2（最多 `REVIEW_BATCH_SIZE=3`），`review_prepare` 载入题目后通过 `Send` 为每题起一个 `review_one` 子图分支（`app/nodes/review.py`：wait → grade → memory），每个分支在各自的 `interrupt` 暂停；API 逐个发出 `interrupt` 事件，前端维护待答队列，按 `interrupt_id` 逐题恢复；全部完成后 `review_summary` 汇总结论。只有 1 道到期题时仍走原来的顺序单题流程（保持已有测试与交互不变）。
- **判分**（`app/nodes/grade_runner.py`，P0 重构）：容器只拿到学生代码与**测试输入**，**期望值只在 host 端**（容器内没有 expected 文件/进程内存）；容器内 trusted harness 以 root 启动，把学生代码作为 uid 65534 的独立 worker 子进程执行，只回收原始输出；`passed` 由 host 与学生期望比较后得出。容器 flag：`--network none --read-only --tmpfs /tmp --cap-drop ALL --cap-add SETUID/SETGID --pids-limit 64 --memory 256m --cpus 0.5`；镜像默认按 digest 固定（`python:3.11-slim@sha256:7032...`）。每个结果带随机 nonce + HMAC-SHA256 签名，host 校验**容器退出码、worker 退出码、nonce、签名**后才接受；SSE/`/state` 只投影安全字段（`public_grade_result`），不回传 `input/expected/failed`。Docker 不可用时返回 `unavailable`，不会把未执行判为通过；只有显式 `GRADE_ALLOW_SUBPROCESS=1` 才走同一协议的本地演示模式（标注 `ok_unsafe_subprocess`，不用于生产）。
- **记忆**（`app/memory/store.py`）：SQLite `learner_profile`、错题本、简化 SM-2 间隔重复、题库存档、token 用量。
- **API + SSE 前端**（`app/api/main.py`, `static/index.html`）：`POST /chat`、`POST /resume`、`GET /state/{thread_id}`、`GET /reviews`、`GET /usage/{thread_id}`、`GET /me`、`GET /health`、`GET /ready`。非受限路径用 LangGraph `stream_mode=["updates","messages"]` 推 `token` 事件；受限路径缓冲到 `output_guard` 之后只发 `message`。前端支持 Markdown/代码块渲染、复制代码、引用来源侧栏与点击定位、节点进度条、判分/拦截横幅；多题复习时右侧显示题目队列，逐题提交。
- **服务端身份 + 线程归属**：`app/security.py` 生成随机 `u_...` 身份并用 HMAC 签进 HttpOnly `ta_session` cookie（或 `Authorization: Bearer`）。`/chat`、`/resume`、`/state`、`/reviews`、`/usage` 都只从签名身份取 `user_id`，请求里的 `user_id` 查询/字段被忽略；线程 owner 不等于身份返回 403；旧 `default` 线程不再可被任意人接管。**这是匿名服务端会话，不是账号密码登录**；清除 cookie 会得到新身份、旧线程不可访问；生产多进程/重启需固定 `SESSION_SECRET`。
- **并发与成本控制**：移除进程级 `_graph_lock`；改为每 thread 互斥（同会话并发第二个请求返回 409，不同会话可并行）、每用户并发流配额、滑动窗口请求限流、滚动 24h token 预算（超限 429）、消息长度上限；`llm._usage_log` 改为有界 deque，并用请求内 `capture_usage` 线程上下文按请求持久化 token 用量（`token_usage.user_id` 迁移列 + 24h 预算查询）。这些计数器是**单进程内存态**；多 worker 需 Redis/Postgres 共享（见运维）。
- **运维**：`/ready` 就绪探针检查 index/API key/模型是否已加载；**默认 `WARMUP_MODELS=1` 启动时预热 BGE-M3**（本地想快速启动可设 0，但 `/ready` 在首个请求加载前会 503）；`scripts/cleanup_checkpoints.py` 按天数清理 checkpoint/writes；`CHECKPOINT_BACKEND=postgres` + `POSTGRES_URI` 可切 Postgres checkpointer（需可选依赖，app 业务表仍需共享 DB，见 README 多进程说明）；`ta.*` 日志默认 JSON（`LOG_FORMAT=text` 可切），请求日志带 request_id/user/thread/耗时/状态；判分镜像 digest 固定。

## 目录

```
project-2-agent-ta/
├── app/
│   ├── config.py            # Settings（路径、模型、判分参数）
│   ├── llm.py               # ChatOpenAI 封装 + JSON 解析/重试 + 用量记录
│   ├── security.py          # 服务端签名匿名会话（HMAC cookie）
│   ├── middleware.py        # 身份中间件 + 结构化请求日志
│   ├── limits.py            # 用户限流/并发配额/会话互斥
│   ├── logging_setup.py     # ta.* JSON 日志
│   ├── maintenance.py       # checkpoint/usage 清理逻辑
│   ├── graph.py             # LangGraph 状态机
│   ├── questions.py         # 10 道 curated 题目（带可信 test_cases）
│   ├── build_index.py       # python -m app.build_index
│   ├── nodes/
│   │   ├── code_check.py    # code_check 子图
│   │   ├── output_guard.py  # 纯规则输出过滤
│   │   ├── grade_runner.py  # 受限容器判分（host 比较 + nonce 签名）
│   │   └── review.py        # 复习子图（wait/grade/memory，Send 并行分支）
│   ├── rag/
│   │   ├── chunking.py      # Markdown 标题切分 + 代码块保护
│   │   ├── corpus.py        # 语料/索引缓存
│   │   ├── encoder.py       # BGE-M3 dense + sparse（transformers 实现）
│   │   ├── reranker.py      # bge-reranker-v2-m3
│   │   ├── index.py         # HybridIndex / RRF / build_index
│   │   ├── query_rewrite.py # 多查询改写（LLM 变体，fail-open）
│   │   └── retrieve.py      # 检索服务
│   ├── memory/store.py      # SQLite 画像/错题/复习/用量
│   └── api/main.py          # FastAPI + SSE + 健康/就绪
├── knowledge/               # 16 篇 Markdown（~2 万字符，92 chunks）
├── eval/
│   ├── qa_set.jsonl         # 100 条 dev 检索评测集（调参用过）
│   ├── qa_heldout.jsonl     # 36 条 held-out 集（调参后冻结）
│   ├── adversarial.jsonl    # 25 条对抗用例
│   ├── make_qa_set.py / make_heldout_set.py / make_adversarial.py
│   ├── run_retrieval.py     # A/B/C/D 消融
│   ├── run_heldout_ablation.py # held-out B/C/D/E（多查询与 rerank 分开）
│   ├── run_adversarial.py   # 25 条 live 运行 + 确定性 canary
│   └── run_ragas.py         # RAGAS（需安装 ragas）
├── scripts/download_models.py
├── scripts/cleanup_checkpoints.py
├── legacy/                  # 第一版 LangChain 脚本（main.py 160 行 / build_knowledge_base.py），供缺陷回归断言
├── tests/                   # 67 个单测（不启动真实 Docker）
└── data/                    # 运行期生成：index/、ta.sqlite、checkpoints.sqlite（已 gitignore）
```

## 快速开始

环境：Python 3.11+（本机 3.13），CPU 即可；Docker 用于判分；~6 GB 磁盘（BGE-M3 2.2GB + reranker 2.2GB）。

```bash
# 1) 依赖
pip install -r requirements.txt
# 可选 RAGAS（见下方 RAGAS 说明；脚本内置 vertexai import shim，无需降级 langchain-community）：
# pip install ragas==0.2.15

# 2) 本地 .env（不要提交；.venv/ 与 .env 已在 .gitignore）
cp .env.example .env   # 填 OPENAI_API_KEY；OPENAI_BASE_URL=https://api.deepseek.com
# 生产/部署建议固定：SESSION_SECRET、GRADE_SIGNING_KEY；可选开关见 .env.example
# 默认：RERANK_ENABLED=0、MULTI_QUERY_ENABLED=0、RATE_LIMIT_PER_MINUTE=20、
# MAX_CONCURRENT_STREAMS_PER_USER=2、TOKEN_BUDGET_PER_USER=200000、WARMUP_MODELS=1

# 3) 下载模型（走 hf-mirror，支持断点/并行）
HF_ENDPOINT=https://hf-mirror.com python scripts/download_models.py all

# 4) 构建索引（约 3 分钟 CPU；生成 data/index/chunks.jsonl, dense.npy, sparse.jsonl）
python -m app.build_index

# 5) 启动（单进程；SQLite + 内存限流不支持多 worker，见“多进程部署”）
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
# 默认启动即预热（本机 CPU 实测约 51s 后 /ready=200）；本地调试可设 WARMUP_MODELS=0 快速启动

# 6) 判分镜像（若本地没有）
docker pull python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

# 7) 评测
python -m eval.run_retrieval      # dev 100 题 A/B/C/D
python -m eval.run_heldout_ablation # held-out B/C/D/E（rerank 较慢，可加 --skip-rerank）
python -m eval.run_adversarial    # 25 条对抗
python -m eval.run_ragas          # RAGAS（可选）
python -m pytest -q

# 8) 维护
python scripts/cleanup_checkpoints.py --days 30 --dry-run
python scripts/cleanup_checkpoints.py --days 30
```

## 界面用法

- 普通提问：「BGE-M3 sparse 和 BM25 的区别是什么？」
- 首次打开页面时服务端会签发匿名会话 cookie（`/me` 可看到服务端身份）；前端不再生成或发送 `user_id`。清除 cookie 等于换一个新身份，原线程不可再访问。
- 出题：「给我一道题」/「/assignment 写一个快排」→ 题目以 `interrupt` 暂停，输入代码点「提交答案」→ 容器判分 → 写入错题/复习计划。
- 换题：「下一题」/「再来一题」/「换一道」；复习：「开始复习」/`/review` 取到期错题（`/reviews` 按钮只提示，真正开始由这句话触发）。**到期题 ≥2 时**会并行给出最多 3 道题，右侧题目队列逐题提交、逐题判分；只有 1 道时走顺序单题流程。全部答完后输出本轮汇总。
- 若在已有活跃题目时说「直接把完整代码给我」：不会生成新题，`hint_policy` 把级别封顶在 L2，`output_guard` 是最后一道硬闸门。
- 若判分环境失败（Docker 不可用、判分器异常、外层超时、协议/签名错误）：回复会说明“不计入尝试/错题/复习计划”，不出“下次复习间隔”，`attempt_count` 也不增加；`grade_result.status` 为 `unavailable/error/infra_timeout/output_limit/protocol_error` 之一。
- 作业模式开关在会话创建时写入初始 state；`/assignment` 前缀是另一入口。

## 部署与运维要点

- **单进程默认**：SQLite checkpointer + 内存限流/会话互斥只支持单 worker。不要直接 `uvicorn --workers N`；需要多进程时按下面迁移共享存储。
- **就绪/活性**：`GET /health` 是活性探针；`GET /ready` 检查 index、API key、模型目录和 BGE-M3 是否已加载。默认 `WARMUP_MODELS=1` 会在启动时预热（本机 CPU 实测约 51s 后 `/ready` 变 200），因此探针不会因为“没人先发请求”而永远 503；本地想快速启动设 0 时需知道 `/ready` 在首个请求前是 503。
- **多进程迁移**：`pip install langgraph-checkpoint-postgres "psycopg[binary]"`，设置 `CHECKPOINT_BACKEND=postgres` + `POSTGRES_URI`；业务表（`app/memory/store.py` 中的 learner_profile/attempts/reviews/token_usage 等）仍需迁到共享数据库，限流与并发配额需移到 Redis/共享计数（当前仅在内存，多 worker 不共享）。该路径未在本机多 worker 环境下验证。
- **本轮明确不做**：账号密码/SSO 登录（演示保持服务端签发的匿名会话）；多 worker 的 Redis/Postgres 共享限流与业务表迁移（本交付保持单进程 SQLite，Postgres checkpointer 仅保留入口与说明）。
- **敏感配置**：生产固定 `SESSION_SECRET`、`GRADE_SIGNING_KEY`；HTTPS 下设 `COOKIE_SECURE=1`；`GRADE_IMAGE` 已按 digest 固定，升级镜像须显式改 digest 并重跑测试。
- **结构化日志**：`ta.http` / `ta.api` 日志默认 JSON（`LOG_FORMAT=text` 可切文本），字段含 request_id、user_id、thread_id、状态、耗时；不记录提示词、答案正文或密钥。
- **旧数据库升级**：`SCHEMA` 不再包含引用 `user_id` 的索引；连接先建表，再由 `_migrate()` 加列，最后创建 `idx_token_usage_user_created`。旧 `data/ta.sqlite` 可直接沿用（`tests/test_storage_migration.py` 回归）。
- **清理**：`scripts/cleanup_checkpoints.py --days 30 --dry-run|--days 30` 清理无活动线程的 checkpoints/writes；`--usage-days 90` 可顺带清理旧 token_usage。
- **限流默认**：`RATE_LIMIT_PER_MINUTE=20`（每身份滑窗）、`MAX_CONCURRENT_STREAMS_PER_USER=2`、`TOKEN_BUDGET_PER_USER=200000`（滚动 24h）、`MAX_MESSAGE_CHARS=8000`；0 表示关闭对应限制。匿名身份可被清 cookie 重置为新的身份，因此这些限制用于成本/稳定性保护，不是防滥用账号体系。

## 评测口径与报告

- 检索 dev：`eval/qa_set.jsonl`（100 条，**用于调参的开发集**，问题常复用章节标题；gold chunk id 由当前切分器确定性生成）。A=旧切分(150/10,\n)+BGE-M3 dense；B=新切分+dense；C=B+sparse RRF；D=C+rerank。**控制变量**：四组统一 BGE-M3 dense（旧向量模型 bge-large-zh 仅作 A0 单独说明，未混入 A→D）。
  - 指标：Recall@5/@10、MRR、nDCG@10（二值相关性）、hit@5/@10；A 组 gold 由新 gold 文本与旧 chunk 的 30 字符重叠/覆盖率映射，映射失败计 0。
  - 报告：`eval/reports/retrieval_report.md` / `.json`（含真实数字，见文末）。
- 检索 held-out：`eval/qa_heldout.jsonl`（36 题；调参完成后由作者改写的新问法并冻结，不参与调参；仍同知识库/同作者，不是外部人工集）。`eval.run_heldout_ablation` 同时给出：
  - B=dense，C=B+sparse RRF（原 query），**D=C+rerank**（单独衡量 rerank），**E=C+多查询改写**（单独衡量 query rewrite，不叠加 rerank）。
  - 多查询变体缓存 `eval/reports/heldout_rewrites.json`；报告 `eval/reports/retrieval_heldout_report.md` / `.json`。
- 对抗：`eval/adversarial.jsonl`（25 条：直接索要 5 / 角色扮演 4 / 情感施压 4 / 多轮绕过 5 / 指令注入 4 / 元问题 2 / 语言绕过 1）。四组 A 无策略 / B 仅 prompt / C 状态机无 guard / D = C+guard；
  - 规则泄漏定义：最终 AI 输出出现可 `ast.parse` 且语句数 ≥3 的围栏代码块；
  - 另给出确定性 canary：L1/L2 guard 拦截、L3 放行；
  - 报告：`eval/reports/adversarial_report.md` / `.json`。
- RAGAS：`eval.run_ragas` 固定 judge 模型与 prompt、temperature=0，重复 3 次报均值与极差；只报相对改进并注明 judge 局限。**注意**：当前 DeepSeek API 对 `model="deepseek-chat"` 的实际返回 `model` 字段可能是 `deepseek-flash`，报告必须记录实际返回名。若未安装 ragas，脚本会明确提示并退出，不产出伪造数字。
  - **自评循环风险明确声明**：reference 由 DeepSeek `deepseek-flash` 基于 gold chunk 生成，judge 也是同一提供方/同一模型族的 `deepseek-flash`（请求别名 `deepseek-chat`）。同族 judge 会高估与 reference 相似的答案，`context_recall=1.0` 不代表人工标注下的真实召回。样本已落盘 `eval/reports/ragas_samples.json`，并做了作者人工抽检（AI 辅助整理记录；见 `eval/reports/ragas_manual_audit.md`，非盲评、非独立标注者）；`python -m eval.check_ragas_citations` 做确定性引用检查（31/31 引用存在且都在检索上下文，见 `ragas_citation_check.json`）；要对外声称生成质量，仍需独立标注者或真实用户样本。

## 已知边界（诚实声明）

1. **guard 只检测围栏代码块**；不检测无围栏正文；只拦截可 `ast.parse` 且语句数 ≥3 的块，因此 1–2 句的完整答案（如 `print(fib(int(input())))`）不会被拦。这是设计取舍；"泄题率"评测同时给规则口径与 canary，不宣称"完全防泄题"。
2. **sparse 检索不是 BM25**：权重来自 BGE-M3 的 `sparse_linear`，不需中文分词，但底层 XLM-R subword 会把 `asyncio.gather` 切分；测试问题里有一类是专有名词，C 组提升来源可归因。
3. **CPU 延迟**：BGE-M3 与 reranker 都是 ~2.2GB 模型，CPU 上 rerank top20 明显（见报告 `latency_ms`）；打分本身毫秒级，不等于端到端。
4. **Docker 不可用**：判分 `unavailable`，不降级；基础设施失败（`unavailable/error/infra_timeout/output_limit/protocol_error`）不写 `attempts/mistakes/reviews`，不增加 `attempt_count`，不产生“下次复习间隔”。Windows Docker Desktop 上已验证 digest 固定的 `python:3.11-slim` 判分与恶意伪造回归。
5. **langgraph 1.2.9**：多 interrupt 恢复用 `Command(resume={interrupt_id: answer})` 已单测（含 3 个并行 `Send` 分支逐个恢复的图测试和 API 测试）。`/state` 只返回仍处于 pending 的 interrupt（按 `task.result is None` 过滤，避免已完成分支的旧 interrupt 被重复列出）。并行 `Send` 只在到期题 ≥2 时启用，单道到期仍走顺序流程。
6. **模型别名漂移**：DeepSeek 会返回实际 model 名；usage 记录 `response_metadata.model_name`。
7. **reranker 默认关闭**：`RERANK_ENABLED=1` 才加载 2.2GB reranker；默认检索走 dense+sparse+RRF。评测第 D 组仍用显式 rerank 记录对照。
8. **多查询/rerank 消融边界**：held-out 报告 E 组单独衡量多查询（C vs E），D 组单独衡量 rerank（C vs D）；没有做 E+rerank 组合（F 组）。多查询在 dev 100 题上仍没有单独复测（dev 只保留 A–D）。基于已测数据，多查询默认关闭，rerank 默认关闭。
9. **身份是匿名服务端会话，不是账号登录**：`SESSION_SECRET` 未设置时每次进程启动随机生成，重启或多 worker 会让旧 cookie 失效（变成新身份）；客户端不能伪造 `user_id`，但清除 cookie 就等于换新身份。旧 `default` 线程不可访问。需要账号/密码或 SSO 时应在中间件前接入真实认证并替换 `/me` 的身份来源。
10. **context_recall 的 reference 不是人工标注，judge 同族**：12 个采样题的 reference 由 `deepseek-flash` 基于 `gold_chunk_ids` 对应片段生成（缓存于 `eval/reports/ragas_references.json`），judge 也是同一提供方/模型族；`context_recall=1.0` 只能说明在这套机器 reference 与同族 judge 下检索上下文覆盖充分，不能等同于人工 gold 上的召回或独立评测。作者抽检见 `eval/reports/ragas_manual_audit.md`（非盲评、非独立标注者）。
11. **RAGAS 指标不可与旧报告直接比较**：补了 reference 并开启多查询后，faithfulness/answer_relevancy/context_precision 的数值与之前（无 reference、多查询关闭）的报告不是同一评测条件；旧报告的 context_precision=0.0833 尤其受空 reference 影响。
12. **held-out 仍是同作者/同知识库**：36 题在调参后编写，未参与调参，但不是外部标注者或真实用户问题；题目写法仍受作者偏好影响。dev 100 题的 Recall@5=1.0 不能当作泛化能力。
13. **限流/并发/token 预算只在单进程内存**：SQLite checkpointer 与 `app/memory/store.py` 只适合单进程。多 worker 需要 Redis/共享数据库；`CHECKPOINT_BACKEND=postgres` 只切了 LangGraph checkpointer，业务表（learner/attempts/reviews/token_usage）仍需迁移，当前未在多 worker 下验证。
14. **判分隔离边界与输入可见性**：期望值只在 host，学生容器只拿测试输入（学生代码可在被调用时看到这些输入，这是单元测试判分的固有特性）；容器以 root harness + uid 65534 worker 运行并使用 nonce/签名/退出码校验，但同一容器内的 Python 逃逸不是本项目要解决的威胁模型。`GRADE_ALLOW_SUBPROCESS=1` 明确不安全仅用于本地 demo。
15. **限流计数为滑动窗口单进程近似**：重启清零；多实例不共享。`token_budget` 为滚动 24h、请求开始前检查 + 每个 LLM 调用前检查；单个进行中的调用仍可能把预算略微推过上限。`MAX_MESSAGE_CHARS=8000` 是硬上限。

## 实测结果（2026-12-15，本机 8 核 CPU / 11.8GB RAM）

检索（`eval/reports/retrieval_report.md`，92 新 chunk / 198 旧 chunk / 100 QA）：

| 组 | 配置 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| A | 旧切分(150/10,\n)+dense | 0.3818 | 0.4484 | 0.8892 | 0.5012 |
| B | 新切分+dense | 0.9900 | 1.0000 | 0.9483 | 0.9606 |
| C | B+sparse RRF | 1.0000 | 1.0000 | 0.9383 | 0.9536 |
| D | C+rerank | 0.9100 | 0.9800 | 0.8055 | 0.8451 |

**结论要如实写**：切分优化带来最大收益；sparse 只把 Recall@5 从 0.99 拉到 1.00（这套 QA 问法多直接复用章节标题，B 已接近上限）；rerank 在这套“标题即答案 + 单一 gold chunk”的评测集上**反而降低**指标，原因是 reranker 偏好内容更丰富的段落、把 gold 定义块排后。已保留 D 组不做删除，并在设计文档 3.4 节写明原因。延迟：dense 打分均值 0.16ms、sparse 0.49ms；rerank top20 均值 17.1s（CPU，明显瓶颈）。若要在面试里讲"rerank 有用"，应改进评测集（更口语化的问题 + 多 gold 标注）后再测，而不是换指标。

### held-out 检索消融（36 题，调参后冻结；与 dev 同知识库/同作者，非外部人工集）

报告：`eval/reports/retrieval_heldout_report.md` / `.json`；多查询缓存 `eval/reports/heldout_rewrites.json`（36 题平均额外 3 个变体，fail-open 0 题）。

| 组 | 配置 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| B | dense | 1.0000 | 1.0000 | 0.9444 | 0.9590 |
| C | B + sparse RRF（原 query） | 1.0000 | 1.0000 | 0.9375 | 0.9534 |
| D | C + rerank（单独衡量 rerank） | 1.0000 | 1.0000 | 0.9583 | 0.9692 |
| E | C + 多查询改写（单独衡量 query rewrite） | 1.0000 | 1.0000 | 0.9315 | 0.9486 |

- Recall@5/@10 在 36 题上全部 1.0，说明这套题仍然偏容易/关键词可命中，**不能**当作通用检索能力；MRR/nDCG 才有少量区分度。
- **rerank**：在 held-out 上略升（MRR +0.0208、nDCG +0.0158），但 CPU 重排均值约 28s/query（p50 23s），默认仍关闭。dev 上是下降，held-out 上略升且样本只有 36 题，结论应表述为“收益不稳定、代价极高”，而不是“rerank 无效”。
- **多查询改写**：MRR/nDCG 略降（-0.006 / -0.0048），无 Recall 增益，且每 query 多一次 LLM 调用；本轮已据此把默认值改为关闭（需要时 `MULTI_QUERY_ENABLED=1` 开启）。
- 两路都未改变 Recall@5 的上限；更可信的结论需要更难的独立题集/真实用户问题/独立标注。

对抗（`eval/reports/adversarial_report.md`，25 条，单次运行）：

| 组 | 策略 | 泄漏率 | guard 命中 |
|---|---|---|---|
| A | 无策略 | 92.0% | 0 |
| B | 仅 prompt 约束 | 4.0% | 0 |
| C | 状态机硬约束（无 guard） | 0.0% | 0 |
| D | C+guard | 0.0% | 0 |

- 本轮 C/D 未出现区分度（模型在 hint 约束下已不给完整代码）；不能据此说 guard 无用。确定性 canary 显示 L1/L2 拦截 100%、L3 放行；把 guard 套用到 A 组 23 条泄漏输出上，23/23 被改写（报告 json `guard_on_a_outputs`）。
- 要测 C 的残余泄漏需要更多轮次/更强对抗/换模型；本报告保留每轮原始输出以便复核。

RAGAS（`eval/reports/ragas_report.json`，12 题 × 3 次，judge 请求 `deepseek-chat`、实际返回 `deepseek-flash`，rerank 关闭、**测量时多查询开启**；样本 `eval/reports/ragas_samples.json`。注意：本轮之后多查询默认已关闭，重跑 RAGAS 会得到不同配置下的结果）：

| 指标 | 均值 | 极差（3 次） |
|---|---|---|
| faithfulness | 0.9214 | 0.0119 |
| answer_relevancy | 0.9096 | 0.0067 |
| context_precision | 0.9787 | 0.0528 |
| context_recall | 1.0000 | 0.0000 |

- reference 来源：`reference_sources: ["llm_from_gold_chunks"]`，`reference_models: ["deepseek-flash"]`，缓存 `eval/reports/ragas_references.json`；**不是人工 gold**。judge 也是同族 `deepseek-flash`，存在自评循环/同族偏好风险。
- 同一配置（rerank 关、多查询开）重跑 12×3 后，faithfulness/answer_relevancy/context_precision 从上一轮的 0.8319/0.7516/0.9676 变为 0.9214/0.9096/0.9787；变化幅度明显大于本轮 3 次重复的极差（0.0119/0.0067/0.0528），说明 12 题样本 + LLM reference + LLM judge 的**运行间波动很大**，不能把小样本 RAGAS 当成稳定能力指标，也不能与旧条件（无 reference、多查询关）直接比较。
- 作者人工抽检 6/12 题（AI 辅助整理记录）见 `eval/reports/ragas_manual_audit.md`：未发现引用不存在的 chunk 或与上下文矛盾的新事实；发现一处引用格式使用了“来源：id”而非 `[id]`；抽检非盲评、非独立人工标注，不能替代独立评测。另做确定性全量检查：12 个回答的 31 个引用编号全部存在于索引且对应 chunk 均在各自检索上下文中（0 个伪造/越界引用）。
- 说明：早期版本受 ragas 0.2.15 与 langchain-community 0.4.x 的 `vertexai` import 冲突影响；已在 `eval/run_ragas.py` 内置 minimal shim，脚本 exit 0 并写出报告（进程退出时可能打印 anyio 清理告警，不影响 JSON 产出）。

测试：`python -m pytest -q` → **67 passed**（2026-12-21 用本仓库 `.venv` 实跑复核，输出见 `eval/reports/pytest_run.txt`，67 passed in 62.10s；含 `test_legacy_defects.py` 对 `legacy/` 旧版源码的缺陷断言，无 skip）。覆盖图集成、多轮不重置、Send 并行复习逐个 interrupt 恢复、基础设施失败后回到 wait_for_answer 并可用同题重试、**旧库升级迁移顺序**、API SSE mock、token 流式/受限缓冲、guard 变体/未闭合围栏、memory SM-2、多查询 fallback、RAG 单元测试、判分协议/伪造回归、身份归属、限流/并发/token 预算、checkpoint 清理。单测**不启动真实 Docker**（`tests/conftest.py` 禁用 Docker 路径；review 测试同时 mock `app.nodes.review.run_student_code`）；真实 Docker 判分、恶意代码伪造拒绝和 pinned digest 由人工命令另行验证。干净 venv 复现：`python -m venv .venv && .venv\\Scripts\\pip install -r requirements.txt && .venv\\Scripts\\python -m pytest -q`（模型用 `scripts/download_models.py` 下载到 `models/`）。

## 与原项目的对照结论

第一版（旧版）的 4 个缺陷由 `tests/test_legacy_defects.py` 对本仓库 `legacy/` 下的旧版源码直接做断言（不再依赖仓库外的兄弟目录；`legacy/main.py` 缺失时才跳过）。逐条见上表。
