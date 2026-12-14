# 检索消融报告

- 语料：new chunks 92；baseline chunks 198；QA 100
- embedding: BAAI/bge-m3 (CPU)；reranker: BAAI/bge-reranker-v2-m3 (CPU)
- A 使用旧切分（150/10, 按 \n）+ BGE-M3 dense（控制变量）；B 新切分 + dense；C + sparse RRF；D + rerank

| 组 | 配置 | Recall@5 | Recall@10 | MRR | nDCG@10 | hit@5 | hit@10 |
|---|---|---|---|---|---|---|---|
| A | A 旧切分+dense | 0.3818 | 0.4484 | 0.8892 | 0.5012 | 0.9800 | 1.0000 |
| B | B 新切分+dense | 0.9900 | 1.0000 | 0.9483 | 0.9606 | 0.9900 | 1.0000 |
| C | C 新切分+RRF | 1.0000 | 1.0000 | 0.9383 | 0.9536 | 1.0000 | 1.0000 |
| D | D RRF+rerank | 0.9100 | 0.9800 | 0.8055 | 0.8451 | 0.9100 | 0.9800 |

## 延迟（ms，仅打分，不含 query embedding / LLM）

| 阶段 | mean | p50 | p95 | max | n |
|---|---|---|---|---|---|
| dense_score | 0.23 | 0.17 | 0.29 | 2.76 | 100 |
| sparse_score | 0.59 | 0.52 | 1.05 | 2.89 | 100 |
| rerank_top20 | 18766.15 | 17996.05 | 25537.21 | 32914.41 | 100 |

注：A 组 gold id 由新切分 gold 按文本重叠映射到旧 chunk，映射规则见 eval/run_retrieval.py；映射失败题 gold 为空，会在 A 组计 0。