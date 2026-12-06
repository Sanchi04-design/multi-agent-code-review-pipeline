| Metric | single | graph-no-rag | graph-fix |
|---|---|---|---|
| Config | single | graph-no-rag | graph + fix |
| Model | `gemini/gemini-3.5-flash-lite` | `gemini/gemini-3.5-flash-lite` | `gemini/gemini-3.5-flash-lite` |
| Cases (bug / clean) | 20 (14 / 6) | 20 (14 / 6) | 20 (14 / 6) |
| Recall, security + logic | 100% | 92% | 100% |
| Precision, security + logic (lower bound) | 92% | 79% | 86% |
| False positives per clean case, security + logic | 0.00 | 0.00 | 0.00 |
| Recall, all categories | 86% | 93% | 100% |
| Recall, logic | 100% | 83% | 100% |
| Recall, performance | 0% | 100% | 100% |
| Recall, security | 100% | 100% | 100% |
| Precision, all categories (lower bound) | 92% | 48% | 54% |
| False positives per clean case, all categories | 0.00 | 0.17 | 0.17 |
| Before critic: Recall, security + logic | – | 100% | 100% |
| Before critic: Precision, security + logic (lower bound) | – | 80% | 86% |
| Before critic: False positives per clean case, security + logic | – | 0.00 | 0.00 |
| Before critic: Recall, all categories | – | 100% | 100% |
| Before critic: Recall, logic | – | 100% | 100% |
| Before critic: Recall, performance | – | 100% | 100% |
| Before critic: Recall, security | – | 100% | 100% |
| Before critic: Precision, all categories (lower bound) | – | 48% | 54% |
| Before critic: False positives per clean case, all categories | – | 0.17 | 0.17 |
| Fix success (test-detectable bugs) | – | – | 92% |
| Fix success, first attempt only (no retry loop) | – | – | 92% |
| Fix success when the bug was detected | – | – | 92% |
| Cost per PR, USD (estimated at paid API rates) | 0.0004 | 0.0019 | 0.0028 |
| Tokens per PR | 709 | 3,490 | 5,329 |
| LLM calls per PR | 1.0 | 4.8 | 7.2 |
| Latency p50 / p95, s (pipeline run) | 1.2 / 24.4 | 4.1 / 51.8 | 12.1 / 80.6 |
