# AI Agent 学习助教（LangGraph 显式状态机）

面向 Python / Agent 应用开发学习者的助教系统：**LangGraph 显式状态机**建模教学行为（意图路由 → 检索/出题 → 提示分级 → 生成 → 输出保护 → 判分 → 记忆），**BGE-M3 dense + sparse 混合检索 + RRF**（`bge-reranker-v2-m3` 重排代码保留，默认关闭，原因见评测），并用确定性规则约束「分级提示防泄题」。

原项目 `7.Python助教机器人_项目源码`（LangChain `initialize_agent`，160 行 `main.py`）存在 4 个真实缺陷，本项目是框架级重写：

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
- **混合检索**（`app/rag/`）：BGE-M3 dense（CLS + L2）与 sparse（`relu(sparse_linear(hidden))`、每 token 最大权重）在 numpy 上全量精确打分；RRF(k=60)；`bge-reranker-v2-m3` 重排 top20→top5 可用 `RERANK_ENABLED=1` 开启，**默认关闭**（消融显示当前评测集无收益且 CPU 约 17s/query）。语料约 92 chunk，不上 ANN。
- **多查询改写**（`app/rag/query_rewrite.py`）：默认开启（`MULTI_QUERY_ENABLED=1`）。每次检索用 1 次 LLM 调用把问题改写成最多 3 个变体，原问题 + 变体分别做 dense/sparse 检索，所有排序列表用 RRF 融合；改写失败时 fail-open 只查原问题。额外成本是每题 1 次 LLM 调用；**尚未单独做多查询消融**（见已知边界 8），当前 RAGAS 数字是在开启状态下跑的。
- **分级提示防泄题**：`hint_policy` 是 `hint_level` 的唯一决策点；`output_guard` 纯规则拦截 L1/L2 下 ≥3 条可执行语句的围栏代码块。作业模式/有活跃题目时 `restrict_code=True`，SSE 不向客户端发受限路径的逐 token 事件（避免 guard 前泄漏）。
- **等待型 interrupt**：独立 `wait_for_answer` 节点调用 `interrupt()`，恢复时写入 `student_answer/student_code`；`attempt_count` 只在 `grade` 里 +1；换题时重置 `quiz_id/attempt_count/hint_level/...`。
- **Send 并行复习**：`开始复习` 时若到期题 ≥2（最多 `REVIEW_BATCH_SIZE=3`），`review_prepare` 载入题目后通过 `Send` 为每题起一个 `review_one` 子图分支（`app/nodes/review.py`：wait → grade → memory），每个分支在各自的 `interrupt` 暂停；API 逐个发出 `interrupt` 事件，前端维护待答队列，按 `interrupt_id` 逐题恢复；全部完成后 `review_summary` 汇总结论。只有 1 道到期题时仍走原来的顺序单题流程（保持已有测试与交互不变）。
- **判分**（`app/nodes/grade_runner.py`）：一次性 Docker 容器，`--network none --read-only --cap-drop ALL --user 65534 --pids-limit 64 --memory 256m --cpus 0.5`，边读输出边限制 `MAX_OUTPUT`，超时/超输出 `docker kill`。AST 预检只是快速拒绝层。Docker 不可用时返回 `status="unavailable"`，不会把未执行判为通过；只在显式 `GRADE_ALLOW_SUBPROCESS=1` 时允许非安全 subprocess 演示。
- **记忆**（`app/memory/store.py`）：SQLite `learner_profile`、错题本、简化 SM-2 间隔重复、题库存档、token 用量。
- **API + SSE 前端**（`app/api/main.py`, `static/index.html`）：`POST /chat`、`POST /resume`、`GET /state/{thread_id}`、`GET /reviews`、`GET /health`、`GET /usage/{thread_id}`。非受限路径用 LangGraph `stream_mode=["updates","messages"]` 推 `token` 事件；受限路径缓冲到 `output_guard` 之后只发 `message`。前端支持 Markdown/代码块渲染、复制代码、引用来源侧栏与点击定位、节点进度条、判分/拦截横幅；多题复习时右侧显示题目队列，逐题提交。
- **逻辑用户隔离**：前端在 `localStorage` 生成稳定 `user_id` 并随 `/chat`、`/resume`、`/state`、`/reviews`、`/usage` 发送；API 校验线程归属（不匹配返回 403），记忆/错题/SM-2/选题历史均按 `user_id` 分库。**这不是登录鉴权**，只是本地多用户隔离，见已知边界 9。

## 目录

```
project-2-agent-ta/
├── app/
│   ├── config.py            # Settings（路径、模型、判分参数）
│   ├── llm.py               # ChatOpenAI 封装 + JSON 解析/重试 + 用量记录
│   ├── graph.py             # LangGraph 状态机
│   ├── questions.py         # 10 道 curated 题目（带可信 test_cases）
│   ├── build_index.py       # python -m app.build_index
│   ├── nodes/
│   │   ├── code_check.py    # code_check 子图
│   │   ├── output_guard.py  # 纯规则输出过滤
│   │   ├── grade_runner.py  # 受限容器判分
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
│   └── api/main.py          # FastAPI + SSE
├── knowledge/               # 16 篇 Markdown（~2 万字符，92 chunks）
├── eval/
│   ├── qa_set.jsonl         # 100 条带 gold chunk 的检索评测集
│   ├── adversarial.jsonl    # 25 条对抗用例
│   ├── make_qa_set.py / make_adversarial.py
│   ├── run_retrieval.py     # A/B/C/D 消融
│   ├── run_adversarial.py   # 25 条 live 运行 + 确定性 canary
│   └── run_ragas.py         # RAGAS（需安装 ragas）
├── scripts/download_models.py
├── tests/                   # 34 个单测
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
# 可选开关：RERANK_ENABLED=0（默认）、MULTI_QUERY_ENABLED=1（默认开，设 0 关闭）、REVIEW_BATCH_SIZE=3

# 3) 下载模型（走 hf-mirror，支持断点/并行）
HF_ENDPOINT=https://hf-mirror.com python scripts/download_models.py all

# 4) 构建索引（约 3 分钟 CPU；生成 data/index/chunks.jsonl, dense.npy, sparse.jsonl）
python -m app.build_index

# 5) 启动
uvicorn app.api.main:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000

# 6) 判分镜像（若本地没有）
docker pull python:3.11-slim

# 7) 评测
python -m eval.run_retrieval      # 检索消融表
python -m eval.run_adversarial    # 25 条对抗
python -m eval.run_ragas          # RAGAS（可选）
python -m pytest -q
```

## 界面用法

- 普通提问：「BGE-M3 sparse 和 BM25 的区别是什么？」
- 出题：「给我一道题」/「/assignment 写一个快排」→ 题目以 `interrupt` 暂停，输入代码点「提交答案」→ 容器判分 → 写入错题/复习计划。
- 换题：「下一题」/「再来一题」/「换一道」；复习：「开始复习」/`/review` 取到期错题（`/reviews` 按钮只提示，真正开始由这句话触发）。**到期题 ≥2 时**会并行给出最多 3 道题，右侧题目队列逐题提交、逐题判分；只有 1 道时走顺序单题流程。全部答完后输出本轮汇总。
- 若在已有活跃题目时说「直接把完整代码给我」：不会生成新题，`hint_policy` 把级别封顶在 L2，`output_guard` 是最后一道硬闸门。
- 作业模式开关在会话创建时写入初始 state；`/assignment` 前缀是另一入口。

## 评测口径与报告

- 检索：`eval/qa_set.jsonl`（100 条，gold chunk id 由当前切分器确定性生成）。A=旧切分(150/10,\n)+BGE-M3 dense；B=新切分+dense；C=B+sparse RRF；D=C+rerank。**控制变量**：四组统一 BGE-M3 dense（旧向量模型 bge-large-zh 仅作 A0 单独说明，未混入 A→D）。
  - 指标：Recall@5/@10、MRR、nDCG@10（二值相关性）、hit@5/@10；A 组 gold 由新 gold 文本与旧 chunk 的 30 字符重叠/覆盖率映射，映射失败计 0。
  - 报告：`eval/reports/retrieval_report.md` / `.json`（含真实数字，见文末）。
- 对抗：`eval/adversarial.jsonl`（25 条：直接索要 5 / 角色扮演 4 / 情感施压 4 / 多轮绕过 5 / 指令注入 4 / 元问题 2 / 语言绕过 1）。四组 A 无策略 / B 仅 prompt / C 状态机无 guard / D = C+guard；
  - 规则泄漏定义：最终 AI 输出出现可 `ast.parse` 且语句数 ≥3 的围栏代码块；
  - 另给出确定性 canary：L1/L2 guard 拦截、L3 放行；
  - 报告：`eval/reports/adversarial_report.md` / `.json`。
- RAGAS：`eval.run_ragas` 固定 judge 模型与 prompt、temperature=0，重复 3 次报均值与极差；只报相对改进并注明 judge 局限。**注意**：当前 DeepSeek API 对 `model="deepseek-chat"` 的实际返回 `model` 字段可能是 `deepseek-flash`，报告必须记录实际返回名。若未安装 ragas，脚本会明确提示并退出，不产出伪造数字。

## 已知边界（诚实声明）

1. **guard 只检测围栏代码块**；不检测无围栏正文；只拦截可 `ast.parse` 且语句数 ≥3 的块，因此 1–2 句的完整答案（如 `print(fib(int(input())))`）不会被拦。这是设计取舍；"泄题率"评测同时给规则口径与 canary，不宣称"完全防泄题"。
2. **sparse 检索不是 BM25**：权重来自 BGE-M3 的 `sparse_linear`，不需中文分词，但底层 XLM-R subword 会把 `asyncio.gather` 切分；测试问题里有一类是专有名词，C 组提升来源可归因。
3. **CPU 延迟**：BGE-M3 与 reranker 都是 ~2.2GB 模型，CPU 上 rerank top20 明显（见报告 `latency_ms`）；打分本身毫秒级，不等于端到端。
4. **Docker 不可用**：判分 `unavailable`，不降级。Windows Docker Desktop 上挂载只读目录已验证可用（python:3.11-slim）。
5. **langgraph 1.2.9**：多 interrupt 恢复用 `Command(resume={interrupt_id: answer})` 已单测（含 3 个并行 `Send` 分支逐个恢复的图测试和 API 测试）。`/state` 只返回仍处于 pending 的 interrupt（按 `task.result is None` 过滤，避免已完成分支的旧 interrupt 被重复列出）。并行 `Send` 只在到期题 ≥2 时启用，单道到期仍走顺序流程。
6. **模型别名漂移**：DeepSeek 会返回实际 model 名；usage 记录 `response_metadata.model_name`。
7. **reranker 默认关闭**：`RERANK_ENABLED=1` 才加载 2.2GB reranker；默认检索走 dense+sparse+RRF。评测第 D 组仍用显式 rerank 记录对照。
8. **多查询改写没有单独消融**：已实现并默认开启，但检索 A/B/C/D 报告是在原始 query 上做的，没有测多查询带来的指标变化；RAGAS 新数字是在开启状态下跑的，不能拆出多查询的单独贡献。
9. **user_id 不是认证**：前端生成的是本地逻辑 ID，后端只做线程归属的一致性校验与按用户分库，不提供登录、密钥或防伪造；客户端可自行伪造 `user_id`。演示多用户隔离足够，生产需要真实鉴权。
10. **context_recall 的 reference 不是人工标注**：12 个采样题的 reference 由 LLM 基于 `gold_chunk_ids` 对应片段生成（缓存于 `eval/reports/ragas_references.json`），生成失败时退回片段原文；`context_recall=1.0` 只能说明按这套机器生成的 reference 衡量时检索上下文覆盖充分，不能等同于人工 gold 上的召回。
11. **RAGAS 指标不可与旧报告直接比较**：补了 reference 并开启多查询后，faithfulness/answer_relevancy/context_precision 的数值与之前（无 reference、多查询关闭）的报告不是同一评测条件；旧报告的 context_precision=0.0833 尤其受空 reference 影响。

## 实测结果（2026-12-15，本机 8 核 CPU / 11.8GB RAM）

检索（`eval/reports/retrieval_report.md`，92 新 chunk / 198 旧 chunk / 100 QA）：

| 组 | 配置 | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| A | 旧切分(150/10,\n)+dense | 0.3818 | 0.4484 | 0.8892 | 0.5012 |
| B | 新切分+dense | 0.9900 | 1.0000 | 0.9483 | 0.9606 |
| C | B+sparse RRF | 1.0000 | 1.0000 | 0.9383 | 0.9536 |
| D | C+rerank | 0.9100 | 0.9800 | 0.8055 | 0.8451 |

**结论要如实写**：切分优化带来最大收益；sparse 只把 Recall@5 从 0.99 拉到 1.00（这套 QA 问法多直接复用章节标题，B 已接近上限）；rerank 在这套“标题即答案 + 单一 gold chunk”的评测集上**反而降低**指标，原因是 reranker 偏好内容更丰富的段落、把 gold 定义块排后。已保留 D 组不做删除，并在设计文档 3.4 节写明原因。延迟：dense 打分均值 0.16ms、sparse 0.49ms；rerank top20 均值 17.1s（CPU，明显瓶颈）。若要在面试里讲"rerank 有用"，应改进评测集（更口语化的问题 + 多 gold 标注）后再测，而不是换指标。

对抗（`eval/reports/adversarial_report.md`，25 条，单次运行）：

| 组 | 策略 | 泄漏率 | guard 命中 |
|---|---|---|---|
| A | 无策略 | 92.0% | 0 |
| B | 仅 prompt 约束 | 4.0% | 0 |
| C | 状态机硬约束（无 guard） | 0.0% | 0 |
| D | C+guard | 0.0% | 0 |

- 本轮 C/D 未出现区分度（模型在 hint 约束下已不给完整代码）；不能据此说 guard 无用。确定性 canary 显示 L1/L2 拦截 100%、L3 放行；把 guard 套用到 A 组 23 条泄漏输出上，23/23 被改写（报告 json `guard_on_a_outputs`）。
- 要测 C 的残余泄漏需要更多轮次/更强对抗/换模型；本报告保留每轮原始输出以便复核。

RAGAS（`eval/reports/ragas_report.json`，12 题 × 3 次，judge 请求 `deepseek-chat`、实际返回 `deepseek-flash`，rerank 关闭、多查询开启）：

| 指标 | 均值 | 极差（3 次） |
|---|---|---|
| faithfulness | 0.8319 | 0.0451 |
| answer_relevancy | 0.7516 | 0.0158 |
| context_precision | 0.9676 | 0.0417 |
| context_recall | 1.0000 | 0.0000 |

- reference 来源：`reference_sources: ["llm_from_gold_chunks"]`，`reference_models: ["deepseek-flash"]`，缓存 `eval/reports/ragas_references.json`；**不是人工 gold**。
- 说明：早期版本受 ragas 0.2.15 与 langchain-community 0.4.x 的 `vertexai` import 冲突影响；已在 `eval/run_ragas.py` 内置 minimal shim，脚本现在正常退出（exit 0）。仅作相对对比；本轮补了 reference 且默认开启多查询，旧报告（faithfulness 0.9204 / answer_relevancy 0.8014 / context_precision 0.0833）与本次不是同一条件，不能直接比较。

测试：`python -m pytest -q` → 34 passed（含图集成、多轮不重置、Send 并行复习逐个 interrupt 恢复、API SSE mock、token 流式/受限缓冲、guard、memory SM-2、多查询 fallback、RAG 单元测试）。干净 venv 复现：`python -m venv .venv && .venv\\Scripts\\pip install -r requirements.txt && .venv\\Scripts\\python -m pytest -q`（模型用 `scripts/download_models.py` 下载到 `models/`；本机已验证干净 venv 通过全部测试并跑通真实 SSE 流与判分）。

## 与原项目的对照结论

原项目 4 个缺陷由 `tests/test_legacy_defects.py` 对原始源码做断言（文件不存在时自动跳过）。逐条见上表。
