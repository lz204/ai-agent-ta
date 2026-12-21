# RAGAS 人工抽检记录（作者抽检，非独立盲评）

> 说明：这不是独立人工评测。抽检由本项目作者完成（AI 辅助整理记录），样本是固定抽查的
> 6/12 个问题（qa_001、qa_017、qa_033、qa_049、qa_065、qa_081），没有交给
> 独立标注者，也没有盲评。参考价值有限，只用于发现明显的引用/事实错误。
> 样本原文在 `eval/reports/ragas_samples.json`。

检查项：
1. 回答是否基于给定上下文，是否出现上下文之外的新事实；
2. 引用编号是否指向 `data/index/chunks.jsonl` 中真实存在的 chunk，且语义上支持该句；
3. `reference` 是否与 gold chunks 一致（reference 本身也是 LLM 生成的，不是人工 gold）。

| 样本 | 问题 | 引用编号存在且相关 | 事实/引用支持 | 备注 |
|---|---|---|---|---|
| qa_001 | 可变对象 vs 不可变对象 | 是（`01-python-basics#0001/#0002`） | 支持 | 回答与 reference 的关键点（原地修改、id、默认参数坑）一致；无新事实 |
| qa_017 | dataclass `frozen=True` | 是（`03-python-oop-exceptions#0002`、`01-python-basics#0001`） | 支持 | 正确指出浅层不可变；示例来自 chunk |
| qa_033 | Agent 常见失败模式 | 是（`05-langchain-agent#0005`、`11-state-machine-engineering#0001`） | 支持 | 四类失败模式与 chunk 一致；“隐式循环”明确标为补充而非失败模式 |
| qa_049 | 小语料为什么不用向量数据库 | 是（`07-rag-hybrid#0002/#0005`、`08-rag-evaluation#0005`、`12-interview#0002`） | 支持 | 计算量、ChromaDB 不支持 sparse、选型要点均能在引用 chunk 找到依据 |
| qa_065 | 提示注入怎么防御 | 是（`10-prompt-engineering#0004` 等，使用“来源：id”格式） | 支持 | 引用编号真实；注意此回答未使用 `[id]` 方括号格式，若后续做正则引用检查需要兼容该写法 |
| qa_081 | 临时目录怎么用 | 是（`13-coding-practice#0004`） | 支持 | 明确说明上下文没有代码示例，未编造 |

结论（仅就这 6 条）：
- 未发现引用不存在 chunk、编造数字或与上下文矛盾的情况；
- 6/6 的 reference 与 gold chunk 中的事实一致（reference 由 LLM 从 gold chunk 生成）；
- 已知格式问题：引用写法存在 `[id]` 与“来源：id”两种，qa_065 未被方括号引用正则覆盖；
- 由于 judge 与 reference 生成器都是 `deepseek-flash` 同族模型，RAGAS 的
  `context_recall=1.0` 不能作为独立人工评测结论；独立评测仍需外部标注者/真实用户样本。

## 附加的确定性检查（全部 12 条样本，不依赖 LLM）

用脚本从 `ragas_samples.json` 的 12 个回答中提取所有 chunk 编号（兼容 `[id]` 与
“来源：id”两种写法），再检查：

1. 编号是否存在于 `data/index/chunks.jsonl`；
2. 该 chunk 的原文是否确实出现在该样本的检索上下文 `contexts` 中。

结果：12 个回答共 31 个引用，**全部通过**（0 个不存在、0 个不在检索上下文）；
12/12 个回答至少引用 1 个来源；11 个回答使用 `[id]` 方括号格式，1 个使用
“来源：id”格式。该检查验证“引用可追溯”，不验证“回答是否正确”，也不替代独立
人工评测。
