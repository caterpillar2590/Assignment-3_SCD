# Evaluation Summary (20261203T082655Z)

- **API**: `http://api-candidate:8000` | **Golden**: `/app/eval/golden.jsonl` (28 questions)
- **Gate**: **FAILED**

## Level 1: Module (Embedding)
| Metric | Value |
| --- | --- |
| Paraphrase mean cosine (n=16) | 0.8314 |
| Unrelated mean cosine (n=16) | 0.5183 |
| Similarity gap | 0.3131 |
| Embed ms / chunk | 92.15 |
| Determinism max diff | 0.0 |

## Level 2: Component (Retrieval)
| Metric | Clean | Typo Noise | Delta |
| --- | --- | --- | --- |
| recall@3 | 0.9286 | 0.9286 | 0.0 |
| recall@5 | 0.9286 | 0.9286 | 0.0 |
| MRR | 1.0 | 1.0 | 0.0 |
| nDCG@5 | 0.9447 | 0.9447 | 0.0 |

## Level 3: End-to-End
| Metric | Value |
| --- | --- |
| Faithfulness (answered) | 1.0 |
| Abstention correctness | 1.0 |
| Citation validity | 1.0 |
| Expect match rate | 0.2381 |
| Latency p50 (ms) | 380.43 |
| Latency p95 (ms) | 44762.67 |
| Judge-human agreement (n=10) | 1.0 |

## Gate Failures
- recall@5 dropped by 0.0714 (from 1.0000 to 0.9286) > max_recall5_drop 0.0200
