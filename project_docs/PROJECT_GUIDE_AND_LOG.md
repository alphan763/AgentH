# Complete Project Documentation: File-by-File Guide & Build Log

## 1. Project Overview (From Beginning to Current MVP)
This project implements a **Local-First Multi-Agent Healthcare Assistant** designed for Apple Silicon (Mac M4). It serves two primary users—**Patients** (checking symptoms and scanning medicine/receipt photos) and **Doctors** (querying longitudinal patient history and structured triage notes)—while prioritizing zero hallucination and strict safety verification.

---

## 2. Directory & File-by-File Purpose Map

```text
AgentH/
├── app.py                          # Milestone 4 FastAPI server: lifespan DB/graph init, REST APIs (/api/patients, /api/chat), & static UI.
├── main.py                         # Demo runner: initializes DB, compiles LangGraph, runs 4 end-to-end test scenarios.
├── interactive_cli.py              # Interactive CLI: role/patient selection, live messages, optional photo path, route & alerts.
├── requirements.txt                # Python dependencies (LangGraph, Ollama, FastAPI, Uvicorn, BM25, sentence-transformers, Pillow).
├── web/                            # Light "Modern Zen" Dual-Portal Frontend served at /.
│   ├── index.html                  # Dual-tab layout (Patient Portal & Doctor EHR Dashboard) with top privacy & patient bar.
│   ├── styles.css                  # Crisp alabaster/teal clinical styling (#F8FAFC canvas, #FFFFFF cards, amber/crimson safety alerts).
│   └── app.js                      # Multipart upload, synthetic sample Rx generator, live SOAP dashboard sync, & Markdown renderer.
├── data/
│   ├── healthcare_mvp.db           # Auto-generated SQLite database storing PAT_1001–PAT_1004, allergies, meds, & SOAP notes.
│   └── uploads/                    # Temporary staging directory for uploaded medicine/prescription images during /api/chat.
├── eval/                           # Milestone 3 automated 60-case clinical evaluation & ablation suite.
│   ├── dataset.py                  # 60 labeled test cases across Categories A–E (safety, look-alikes, emergencies, abstention, EHR).
│   ├── run_benchmark.py            # Runs 3-way ablation (Single-LLM, Dense-RAG, AgentH Full) on live local M4 inference.
│   ├── benchmark_results.json      # Full per-case latencies, predictions, and summary metrics.
│   └── RESULTS_SUMMARY.md          # Generated Markdown ablation comparison table.
├── src/
│   ├── state.py                    # Defines HealthcareState (TypedDict) shared across the multi-agent workflow.
│   ├── graph.py                    # Wires the agents into a directed LangGraph state machine with conditional routing.
│   ├── database/
│   │   └── db_setup.py             # Creates SQL tables, idempotently seeds PAT_1001–PAT_1004, and exposes safe read/write functions.
│   ├── rag/
│   │   └── dual_rag.py             # Implements Dual Hybrid RAG (16 drugs / 32 chunks + isolated notes via BM25 + BGE RRF k=60).
│   └── agents/
│       └── nodes.py                # Specialized agent nodes, qwen2.5vl->minicpm-v VLM fallback, & word-boundary safety rules.
├── research_paper/                 # Everything needed to write & benchmark your academic research paper.
│   ├── RESEARCH_REQUIREMENTS.md    # Novelty statement, implemented architecture, live M4 benchmarks, & ablation plan.
│   ├── METHODOLOGY_DRAFT.md        # Publication-ready System Architecture & Methodology section (with RRF math & diagram).
│   ├── RESULTS_AND_ABLATION.md     # Publication-ready Experimental Results, LaTeX tables, & Error Analysis.
│   └── LITERATURE_REVIEW.md        # Structured comparison table of the 6 foundational papers.
└── project_docs/                   # Complete engineering log and setup guide.
    └── PROJECT_GUIDE_AND_LOG.md    # This file: explains every file, what has been built, and next steps.
```

---

## 3. What Has Been Completed So Far (Milestones 1, 2, 3 & 4)
1. **Shared Multi-Agent State (`src/state.py`):** Structured memory passing user role, images, extracted drugs, SQL records, RAG chunks, safety flags, and citations.
2. **Multi-Patient Relational EHR Database (`src/database/db_setup.py`):** SQLite schema with foreign-key integrity across `patients`, `patient_allergies`, `medications`, and `triage_encounters`, idempotently seeded with 4 diverse clinical profiles:
   - `PAT_1001` (Aarav Sharma, 42M — *Mild Gastritis*, *Type 2 Diabetes*, *Severe Penicillin Allergy*).
   - `PAT_1002` (Meera Nair, 29F — *Third-Trimester Pregnancy*, *Iron Deficiency Anemia*, *Moderate Sulfonamide Allergy*).
   - `PAT_1003` (Rajesh Verma, 67M — *Chronic Kidney Disease Stage 3b*, *Peptic Ulcer History*, *Hypertension*, *Codeine Allergy*).
   - `PAT_1004` (Ananya Rao, 8F — *Pediatric Age 8*, *Mild Intermittent Asthma*, *Seasonal Allergic Rhinitis*).
3. **Dual-Partitioned Hybrid RAG — Milestone 2 & 3 (`src/rag/dual_rag.py`):**
   - **True Hybrid Sparse + Dense Retrieval via Reciprocal Rank Fusion (RRF, `k=60`):** Fuses `BM25Okapi` (with numeric dosage stop-token filtering) and `BAAI/bge-small-en-v1.5` cosine similarity (`min_dense_score=0.72`) with graceful BM25-only offline fallback.
   - **RAG Engine A (Expanded 16 Drugs / 32 Section-Tagged Chunks):** Covers Indian & global medications including look-alike pairs (*Celebrex/Celecoxib* vs. *Celexa/Citalopram*, *Lasix/Furosemide* vs. *Losec/Omeprazole*, *Novamox* vs. *Norvasc*, *Azithral* vs. *Atorva*), *Diclofenac*, *Metformin*, *Cetirizine*, *Pantoprazole*, *Co-trimoxazole*, and *Aspirin*.
   - **RAG Engine B:** Patient clinical notes for `PAT_1001`–`PAT_1004`, strictly isolated by `patient_id` metadata filtering prior to lexical or dense scoring.
4. **LangGraph Multi-Agent Workflow (`src/agents/nodes.py` & `src/graph.py`):**
   - *Supervisor Node:* Deterministic emergency red-flag check + role/modality routing (`emergency`, `vision_rx`, `ehr_query`, `symptom_intake`).
   - *Emergency Node:* Fast-exit deterministic urgent care alert without LLM latency.
   - *Symptom Intake Node:* Converts messy patient text into structured symptoms via `qwen2.5:7b`, logs a SOAP note into SQLite, and refreshes `patient_sql_profile`.
   - *Vision Rx Node:* Base64-encodes real local prescription/medicine images (`data:<mime>;base64,...`), invokes `qwen2.5vl:7b` with automatic fallback to `minicpm-v` (verified live on Apple M4), and falls back gracefully to filename hints / unknown-drug preservation during mock tests.
   - *EHR Query Node:* Retrieves longitudinal patient records for doctors.
   - *Clinical Safety Verifier Node:* Word-boundary brand-to-salt checker (`\b...\b` with loop break) cross-verifying SQL allergies (Penicillin, Sulfa), gastric/ulcer NSAID conflicts, CKD/renal risks, pregnancy contraindications, and pediatric/asthma rules, plus mandatory out-of-KB abstention.
5. **End-to-End Runner, Interactive CLI & 60-Case Benchmark (`main.py`, `interactive_cli.py`, `eval/`):**
   - `main.py` runs 4 automated demo scenarios.
   - `interactive_cli.py` provides an interactive terminal loop with role switching (`patient` / `doctor`), custom `patient_id`, and optional photo attachment.
   - `eval/run_benchmark.py` runs a 60-case ablation benchmark (`eval/dataset.py`) comparing `Single-LLM Raw`, `LLM + Dense RAG Only`, and `AgentH Full`, saving outputs to `eval/benchmark_results.json` and `eval/RESULTS_SUMMARY.md` (`100.0%` across all categories, `0.0%` unknown-drug hallucination, `0.600s` mean latency).
6. **FastAPI Backend & Modern Zen Dual-Portal Web UI — Milestone 4 (`app.py`, `web/`):**
   - `app.py` initializes SQLite & compiles LangGraph on lifespan startup, serves `web/` at `/`, and exposes `GET /api/patients`, `GET /api/patient/{patient_id}`, and `POST /api/chat` (multipart image upload + temporary `data/uploads/` staging).
   - `web/` (`index.html`, `styles.css`, `app.js`) provides a light, minimalist "Modern Zen" Dual-Portal UI with a synced patient selector (`PAT_1001`–`PAT_1004`), **Patient Portal** (quick sample chips, drag-and-drop Rx photo scanner, color-coded safety alerts, citations, latency pills), and **Doctor EHR Dashboard** (demographics, allergies, active medications, isolated RAG Engine B clinical notes, and live-updating AI triage SOAP encounters).

---

## 4. How to Run AgentH on Your Mac M4

### Step 1: Activate Python Virtual Environment
```bash
cd AgentH
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Start Ollama & Pull Local Models (One-Time Setup)
```bash
brew services start ollama
ollama pull qwen2.5:7b
ollama pull qwen2.5vl:7b
ollama pull minicpm-v
ollama list
```

### Step 3: Run the 4-Scenario Verification Suite
```bash
python3 main.py
```

### Step 4: Launch the Interactive CLI
```bash
python3 interactive_cli.py
```
Inside `interactive_cli.py`, choose `patient` or `doctor`, enter a `patient_id` (`PAT_1001`–`PAT_1004`), type live messages, and optionally attach a local image path (or press `Enter` to skip). Type `/switch` to change role/patient or `exit` to quit.

### Step 5: Run the 60-Case Evaluation & Ablation Benchmark
```bash
./venv/bin/python eval/run_benchmark.py
```
Outputs full per-case logs to `eval/benchmark_results.json` and the summary table to `eval/RESULTS_SUMMARY.md`.

### Step 6: Launch the FastAPI Backend & Modern Zen Web UI
```bash
./venv/bin/uvicorn app:app --reload
```
Then open `http://127.0.0.1:8000` in your browser to switch between **Patient Portal** and **Doctor EHR Dashboard** across `PAT_1001`–`PAT_1004`.

---

## 5. Completed & Future Milestones (Roadmap)
- **Milestone 2 (Completed — Hybrid Dense + Sparse RAG):** `sentence-transformers` (`BAAI/bge-small-en-v1.5`) + `BM25Okapi` fused via Reciprocal Rank Fusion (`k=60`) in `src/rag/dual_rag.py`, plus `interactive_cli.py`.
- **Milestone 3 (Completed — Vision Runtime, Expanded EHR/KB & 60-Case Ablation Suite):** `minicpm-v` live multimodal OCR fallback, 16-drug KB (32 chunks), 4-patient EHR (`PAT_1001`–`PAT_1004`), `eval/run_benchmark.py`, and `research_paper/RESULTS_AND_ABLATION.md`.
- **Milestone 4 (Completed — FastAPI Backend & Modern Zen Dual-Portal UI):** `app.py` REST endpoints + `web/` (`index.html`, `styles.css`, `app.js`) delivering live multimodal symptom/Rx intake synced with the Doctor Longitudinal EHR Dashboard.
- **Milestone 5 (Future — Streaming & Large-Scale Clinical Validation):** Add Server-Sent Events (SSE) token streaming and expand evaluation to 200+ Synthea EHR records and real-world prescription image datasets (MIRAGE protocol).
