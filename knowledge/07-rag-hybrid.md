# RAG：切分、嵌入与混合检索

## 切分策略

固定字符切分简单但会把代码块、标题和句子切断。推荐按 Markdown 标题形成 section，再在 section 内按段落聚合到目标大小；围栏代码块视为原子块，宁可超过 chunk_size 也不切开。chunk_size 512 字符、overlap 64 字符是中文技术文档的常见起点，最终要用评测集验证。

切分对检索的影响：chunk 太小，单个 chunk 语义不完整，召回的上下文不够生成答案；chunk 太大，一个向量平均了多个主题，相似度被稀释，而且 rerank 的输入变长变慢。overlap 可以缓解"答案跨 chunk 边界"的问题，但会带来重复召回，需要在指标上观察。

## Dense 与 Sparse

Dense 向量把语义编码进连续空间，能匹配"意思相近但用词不同"的文本（同义改写、跨语言）。Sparse 向量保留词项级别的权重，能精确匹配专有名词、代码标识符、型号。两者互补：学生问 `asyncio.gather` 的用法，dense 可能召回"并发编程"泛论，sparse 能命中包含该标识符的片段。

BGE-M3 同一模型输出 dense（CLS 池化 + L2 归一化）与 sparse（`relu(sparse_linear(hidden))`，每个 token 取最大权重，去掉特殊 token）。sparse 不是 BM25：它不需要中文分词，权重由模型学习得到；但底层仍用 XLM-R 的 subword tokenizer，代码标识符也可能被切分。

## RRF 融合

Reciprocal Rank Fusion 只利用排名，不依赖两路分数的量纲：`score = Σ 1/(k + rank)`，k 常取 60。优点是无需校准 dense 余弦与 sparse 点积的尺度，缺点是丢弃了分数差的大小。融合前两路各取 top 20，融合后取 top 20 再 rerank。

## Rerank

Cross-encoder 把 query 和 passage 拼接后一起编码，直接输出相关性分数，比双塔的余弦更准，但无法预先索引，只能对候选集重排。常用做法是召回 top 20–50，rerank 到 top 5。CPU 上 rerank 是延迟大户，要单独计时，不要把它算进"检索打分 <10ms"。

## 小语料为什么不用向量数据库

100 个 chunk 的全量矩阵乘是 `(100,1024) @ (1024,)`，耗时在毫秒级；ANN 索引在这么小的规模上不仅没必要，还可能因近似召回损失精确度。ChromaDB 只提供 dense ANN，不原生支持 BGE-M3 的学习型 sparse 权重，所以本项目直接 numpy + 本地文件持久化，规模上去再换 Qdrant/Milvus。

## 评测指标

- Recall@K：gold chunk 中出现在前 K 的比例。
- MRR：第一个相关结果的倒数排名，多个相关时取最靠前的。
- nDCG@K：按排名折损的累计增益，二值相关性时 IDCG@K 是前 min(K, |gold|) 个位置全相关的理想值。
- 消融要控制变量：同一份 QA、同一批 gold chunk id、embedding 模型固定（除非研究嵌入模型），只改切分/融合/rerank 之一。
