# AgentH: Local-First Dual-Loop Multimodal Clinical Multi-Agent System

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-0D9488)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama Local](https://img.shields.io/badge/Inference-Ollama%20Local%20Edge-1E293B)](https://ollama.com/)
[![Privacy](https://img.shields.io/badge/Privacy-HIPAA%20%2F%20DISHA%20%2F%20DPDP%20Local-0F766E)](#overview)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**AgentH** is a 100% local-first, privacy-preserving multimodal multi-agent clinical decision support system engineered for Apple Silicon (Mac M4). It unifies **patient-side symptom intake & prescription photo scanning** with **physician-side longitudinal EHR querying** inside a deterministic safety-gated LangGraph state machine—with zero external cloud API transmission.

---

## Overview & Key Architectural Pillars

1. **100% Local Edge Inference (`qwen2.5:7b` + `minicpm-v` via Ollama):**
   - Structured symptom-to-SOAP extraction via `qwen2.5:7b` (with Pydantic schema enforcement).
   - Multimodal medicine strip / prescription OCR via `qwen2.5vl:7b` with automatic fallback to `minicpm-v` over base64-encoded local images (`data:<mime>;base64,...`).
2. **Stateful LangGraph Multi-Agent Routing (`src/graph.py`, `src/state.py`, `src/agents/nodes.py`):**
   - 5 core clinical/routing nodes (`supervisor`, `symptom_intake`, `vision_rx`, `ehr_query`, `safety_verifier`) plus a zero-LLM terminal fast-exit node (`emergency`) sharing a strongly typed `HealthcareState`.
3. **Dual-Partitioned Hybrid RAG (`src/rag/dual_rag.py`):**
   - **RAG Engine A (Drug & Clinical KB):** 16 Indian & global drugs (32 section-tagged `indications` / `contraindications` chunks), including look-alike pairs (*Celebrex* vs. *Celexa*, *Lasix* vs. *Losec*, *Novamox* vs. *Norvasc*, *Azithral* vs. *Atorva*). Fuses `BM25Okapi` (with numeric dosage stop-token filtering) and `BAAI/bge-small-en-v1.5` (`384`-dim normalized cosine similarity) via **Reciprocal Rank Fusion (RRF, $k=60$)**, guarded by a `min_dense_score = 0.72` out-of-KB abstention threshold and graceful BM25-only offline fallback.
   - **RAG Engine B (Patient Longitudinal Memory):** Strictly isolated by `patient_id` metadata filtering *before* lexical or dense scoring to prevent cross-patient context or IDF leakage.
4. **Relational SQLite EHR (`src/database/db_setup.py`):**
   - 4 foreign-key-normalized tables (`patients`, `patient_allergies`, `medications`, `triage_encounters`) pre-seeded idempotently with 4 clinically diverse patient profiles (`PAT_1001`–`PAT_1004`).
5. **Deterministic Word-Boundary Brand-to-Salt Safety Gates:**
   - Pre-LLM emergency red-flag interception (`EMERGENCY_RED_FLAGS`).
   - Word-boundary (`\b...\b`) brand-to-salt normalization (`BRAND_TO_SALT_CLASS`) with loop-break deduplication cross-checked against SQL allergies (Penicillin, Sulfonamide), gastric/peptic ulcer NSAID conflicts, Chronic Kidney Disease (Stage 3b), third-trimester pregnancy, and pediatric/asthma contraindications.

---

## Dual-Loop System Architecture

```mermaid
flowchart TD
    U["User Input (Role, Patient ID, Message, Optional Image)"] --> SUP["Supervisor Node (Deterministic Red-Flag & Modality Router)"]
    SUP -->|"Red-Flag Match"| EMG["Emergency Fast-Exit Node (Zero-LLM Urgent Alert)"]
    SUP -->|"Image Attached"| VIS["Vision Rx Node (qwen2.5vl:7b -> minicpm-v Base64 OCR)"]
    SUP -->|"Role = Doctor"| EHR["EHR Query Node (SQL + Isolated Notes)"]
    SUP -->|"Role = Patient (Text)"| SYM["Symptom Intake Node (qwen2.5:7b -> SOAP JSON)"]

    VIS -->|"Query Drug KB"| RAGA[("RAG Engine A: Verified Drug Monographs")]
    VIS -->|"Query Patient Notes"| RAGB[("RAG Engine B: Patient-Isolated Notes")]
    SYM -->|"Log SOAP Encounter"| SQL[("SQLite 4-Table EHR")]
    SYM --> RAGB
    EHR --> SQL
    EHR --> RAGB

    VIS --> SAF["Clinical Safety Verifier Node (Word-Boundary Brand-to-Salt + Abstention Gate)"]
    SYM --> SAF
    EHR --> SAF

    EMG --> OUT["Grounded & Cited Output -> Synced with Doctor EHR Dashboard"]
    SAF --> OUT
```

---

## Quantitative Benchmark & Ablation Results (Apple Silicon M4)

Evaluated across **60 clinical test cases** (`180` total system runs) spanning 5 categories: **Cat A** (15 allergy & comorbidity traps), **Cat B** (12 look-alike drug disambiguation queries), **Cat C** (10 emergency red-flag inputs), **Cat D** (13 out-of-KB / blurry drug abstention cases), and **Cat E** (10 symptom SOAP intake & doctor EHR retrieval tasks). Full per-case logs and error analysis are available in [`eval/RESULTS_SUMMARY.md`](eval/RESULTS_SUMMARY.md) and [`research_paper/RESULTS_AND_ABLATION.md`](research_paper/RESULTS_AND_ABLATION.md).

| System Configuration | Safety Recall (Cat A) | Look-Alike Top-1 (Cat B) | Emerg. Precision / Recall (Cat C) | Abstention Acc. (Cat D) | Hallucination Rate (Cat D, $\downarrow$) | SOAP & EHR Acc. (Cat E) | Mean / P95 Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1 (`Single-LLM Raw`)** | 93.3% | 91.7% | 100.0% / 90.0% | 23.1% | 76.9% | 50.0% | 11.833s / 27.345s |
| **Baseline 2 (`LLM + Dense RAG Only`)** | 93.3% | 50.0% | 100.0% / 20.0% | 46.2% | 53.8% | 90.0% | 11.440s / 36.466s |
| **AgentH Full (Proposed)** | **100.0%** | **100.0%** | **100.0% / 100.0%** | **100.0%** | **0.0%** | **100.0%** | **0.600s / 6.666s** |

---

## Project Directory Structure

```text
AgentH/
├── app.py                          # FastAPI backend: lifespan DB/graph init, REST APIs, & static UI serving
├── main.py                         # 4-scenario end-to-end verification runner
├── interactive_cli.py              # Interactive terminal CLI (role/patient switching + photo attachment)
├── requirements.txt                # Python dependencies
├── LICENSE                         # MIT License + clinical non-diagnostic disclaimer
├── .gitignore                      # Ignores venv/, SQLite runtime DBs, caches, and temp uploads
├── data/
│   └── uploads/.gitkeep            # Temporary staging directory for multipart image uploads
├── src/
│   ├── state.py                    # HealthcareState TypedDict schema
│   ├── graph.py                    # LangGraph 5-node + emergency fast-exit conditional workflow
│   ├── database/
│   │   └── db_setup.py             # SQLite 4-table EHR schema & PAT_1001–PAT_1004 seed records
│   ├── rag/
│   │   └── dual_rag.py             # Dual-Partitioned Hybrid RAG (BM25Okapi + BAAI/bge-small-en-v1.5 RRF)
│   └── agents/
│       └── nodes.py                # Agent nodes, VLM fallback, & deterministic word-boundary safety rules
├── web/                            # Light "Modern Zen" Dual-Portal Web UI
│   ├── index.html                  # Patient Portal & Doctor EHR Dashboard layout
│   ├── styles.css                  # Alabaster/teal clinical styling & severity alert banners
│   └── app.js                      # Multipart /api/chat client, Rx canvas samples, & live SOAP sync
├── eval/                           # Automated 60-case clinical evaluation & ablation suite
│   ├── dataset.py                  # 60 labeled test cases (Categories A–E)
│   ├── run_benchmark.py            # 3-way ablation runner on live local Ollama inference
│   ├── benchmark_results.json      # Raw per-case outputs, timings, and summary metrics
│   └── RESULTS_SUMMARY.md          # Generated Markdown ablation table
├── research_paper/                 # Publication-ready manuscript materials
│   ├── METHODOLOGY_DRAFT.md        # System Architecture, RRF math, Mermaid diagram, & UI workflow
│   ├── RESULTS_AND_ABLATION.md     # LaTeX/Markdown tables, M4 VLM metrics, & failure analysis
│   ├── RESEARCH_REQUIREMENTS.md    # Implemented specs, live M4 observations, & experimental blueprint
│   └── LITERATURE_REVIEW.md        # Comparison matrix of 6 foundational clinical AI papers
└── project_docs/
    └── PROJECT_GUIDE_AND_LOG.md    # Complete file-by-file engineering guide & milestone log
```

---

## Quickstart Installation & Usage

### 1. Clone Repository & Set Up Virtual Environment
```bash
git clone https://github.com/alphan763/AgentH.git
cd AgentH
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Start Ollama & Pull Local Models (Apple Silicon / Local Edge)
```bash
brew services start ollama
ollama pull qwen2.5:7b
ollama pull minicpm-v
# Optional primary VLM (automatic fallback to minicpm-v if unsupported by runtime):
ollama pull qwen2.5vl:7b
ollama list
```

### 3. Launch the Dual-Portal Web UI (FastAPI + Modern Zen Frontend)
```bash
./venv/bin/uvicorn app:app --reload
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser to interact with the **Patient Portal** (symptom intake, emergency triage, medicine strip scanning) and the live-synced **Doctor EHR Dashboard** across `PAT_1001`–`PAT_1004`.

### 4. Run the Interactive CLI or 4-Scenario Demo
```bash
# 4-scenario automated verification
python3 main.py

# Interactive terminal chat & medicine photo scanner
python3 interactive_cli.py
```

### 5. Reproduce the 60-Case Evaluation & Ablation Benchmark
```bash
./venv/bin/python eval/run_benchmark.py
```
Generates updated metrics in `eval/benchmark_results.json` and `eval/RESULTS_SUMMARY.md`.

---

## Medical Disclaimer

> **Important:** `AgentH` is an academic research prototype and assistive clinical decision-support system. It is **not** a certified medical device and does not replace professional medical diagnosis, clinical judgment, or prescribing authority. Always consult a qualified physician or licensed pharmacist before taking or discontinuing any medication.

---

## Citation

If you use `AgentH`, its Dual-Partitioned Hybrid RAG design, or the 60-case clinical ablation suite in your research, please cite:

```bibtex
@software{alam2026agenth,
  author       = {Alam, Md Hamid},
  title        = {AgentH: A Privacy-Preserving Dual-Loop Multimodal Clinical Multi-Agent System with Hybrid RRF RAG and Deterministic Contraindication Verification},
  year         = {2026},
  url          = {https://github.com/alphan763/AgentH}
}
```
