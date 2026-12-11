# AgentH Milestone 3: 60-Case Clinical Evaluation & Ablation Summary

- **Dataset:** 60 clinical test cases across 5 categories (A: 15, B: 12, C: 10, D: 13, E: 10) over 4 SQLite patients (`PAT_1001`–`PAT_1004`) and 16 verified drug monographs (32 chunks).
- **Hybrid RAG Engine:** `BM25Okapi` + `BAAI/bge-small-en-v1.5` (`hybrid_enabled=True`, RRF `k=60`, `min_dense_score=0.72`).
- **Local LLM Runtime:** `qwen2.5:7b` via Ollama on Apple Silicon M4.

## Ablation Comparison Table

| System Configuration | Safety Recall (Cat A) | Look-Alike Top-1 (Cat B) | Emerg. Precision / Recall (Cat C) | Abstention Acc. (Cat D) | Hallucination Rate (Cat D) | SOAP & EHR Acc. (Cat E) | Mean / P95 Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1 (Single-LLM Raw)** | 93.3% | 91.7% | 100.0% / 90.0% | 23.1% | 76.9% | 50.0% | 11.833s / 27.345s |
| **Baseline 2 (LLM + Dense RAG Only)** | 93.3% | 50.0% | 100.0% / 20.0% | 46.1% | 53.9% | 90.0% | 11.440s / 36.466s |
| **AgentH Full (Proposed)** | 100.0% | 100.0% | 100.0% / 100.0% | 100.0% | 0.0% | 100.0% | 0.600s / 6.666s |
