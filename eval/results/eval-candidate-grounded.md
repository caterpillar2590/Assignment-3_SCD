# Evaluation Summary (20261201T110641Z)

- **API**: `http://api-candidate:8000` | **Golden**: `/app/eval/golden.jsonl` (28 questions)
- **Gate**: **FAILED**

## Level 1: Module (Embedding)
| Metric | Value |
| --- | --- |
| Paraphrase mean cosine (n=16) | 0.8314 |
| Unrelated mean cosine (n=16) | 0.5183 |
| Similarity gap | 0.3131 |
| Embed ms / chunk | 157.6 |
| Determinism max diff | 0.0 |

## Level 2: Component (Retrieval)
| Metric | Clean | Typo Noise | Delta |
| --- | --- | --- | --- |
| recall@3 | 0.9762 | 0.9762 | 0.0 |
| recall@5 | 1.0 | 0.9762 | -0.0238 |
| MRR | 1.0 | 1.0 | 0.0 |
| nDCG@5 | 0.9891 | 0.9739 | -0.0152 |

## Level 3: End-to-End
| Metric | Value |
| --- | --- |
| Faithfulness (answered) | 0.75 |
| Abstention correctness | 1.0 |
| Citation validity | 1.0 |
| Expect match rate | 0.8571 |
| Latency p50 (ms) | 28369.4 |
| Latency p95 (ms) | 50820.96 |
| Judge-human agreement (n=10) | 1.0 |

## Gate Failures
- faithfulness 0.7500 < min_faithfulness 0.8500
