# System Architecture & Methodology (Publication Draft)

> **Target Venues:** IEEE / Springer Clinical AI & Biomedical Informatics Manuscripts  
> **Codebase Alignment:** Synchronized with `AgentH` (`src/graph.py`, `src/state.py`, `src/agents/nodes.py`, `src/rag/dual_rag.py`, `src/database/db_setup.py`).

---

## 1. Overview & Privacy-Preserving Design Principles

Clinical decision support systems deployed on cloud-hosted Large Language Models (LLMs) face two fundamental barriers in real-world outpatient care: (i) transmission of Protected Health Information (PHI) to external inference APIs, and (ii) ungrounded generative hallucinations when mapping colloquial brand names or noisy prescription images to patient-specific contraindications.

To address both limitations, we introduce **AgentH**, a 100% local-first, privacy-preserving dual-loop multi-agent clinical decision support architecture executing entirely on consumer unified-memory hardware (Apple Silicon M4 via Ollama). The system unifies two clinical workflows within a single typed state graph:

1. **Patient Loop (Multimodal Intake & Medication Safety):** Converts unstructured symptom narratives into structured SOAP notes (`qwen2.5:7b` with Pydantic schema enforcement) and extracts brand names, active salts, and dosages from user-submitted medicine or prescription images (`qwen2.5vl:7b` via base64 multimodal encoding).
2. **Physician Loop (Longitudinal EHR Retrieval):** Provides clinicians with structured relational EHR summaries alongside semantically and lexically retrieved longitudinal encounter notes.

All generative outputs pass through a **deterministic clinical safety verification gate** grounded in a 4-table relational SQLite EHR and a **Dual-Partitioned Hybrid RAG** engine before any response is surfaced to the user.

---

## 2. Multi-Agent State Machine Architecture

The orchestration layer is implemented as a directed conditional state machine (`StateGraph`) over a shared typed state $\mathcal{S}$ (`HealthcareState`), containing five primary functional nodes (`supervisor`, `symptom_intake`, `vision_rx`, `ehr_query`, `safety_verifier`) plus a deterministic terminal fast-exit node (`emergency`).

```mermaid
flowchart TD
    U["User Input (Role, Patient ID, Message, Optional Image)"] --> SUP["Supervisor Node (Deterministic Red-Flag & Modality Router)"]
    SUP -->|"Red-Flag Match"| EMG["Emergency Fast-Exit Node (Zero-LLM Urgent Alert)"]
    SUP -->|"Image Attached"| VIS["Vision Rx Node (qwen2.5vl:7b Base64 OCR)"]
    SUP -->|"Role = Doctor"| EHR["EHR Query Node (SQL + Isolated Notes)"]
    SUP -->|"Role = Patient (Text)"| SYM["Symptom Intake Node (qwen2.5:7b -> SOAP JSON)"]

    VIS -->|"Query Drug KB"| RAGA[("RAG Engine A: Verified Drug Monographs")]
    VIS -->|"Query Patient Notes"| RAGB[("RAG Engine B: Patient-Isolated Notes")]
    SYM -->|"Log SOAP Encounter"| SQL[("SQLite 4-Table EHR")]
    SYM --> RAGB
    EHR --> SQL
    EHR --> RAGB

    VIS --> SAF["Clinical Safety Verifier Node (Brand-to-Salt + Allergy/Abstention Gate)"]
    SYM --> SAF
    EHR --> SAF

    EMG --> OUT["Grounded & Cited Output"]
    SAF --> OUT
```

### 2.1 Shared State Schema (`HealthcareState`)
Every node reads from and writes partial updates to a strongly typed state tuple:
$$\mathcal{S} = \langle r_{\text{user}}, p_{\text{id}}, m, x_{\text{img}}, \rho, \mathbb{I}_{\text{emerg}}, \mathbf{y}_{\text{sym}}, \mathcal{M}_{\text{ext}}, \mathcal{C}_{\text{drug}}, \mathcal{P}_{\text{SQL}}, \mathcal{C}_{\text{notes}}, \mathcal{W}, \mathcal{Z}, y_{\text{final}} \rangle$$
where $r_{\text{user}} \in \{\text{patient}, \text{doctor}\}$, $p_{\text{id}}$ is the unique patient identifier, $m$ is the raw user utterance, $x_{\text{img}}$ is an optional local image path, $\rho$ is the selected route, $\mathcal{W}$ stores deterministic safety warnings, $\mathcal{Z}$ stores mandatory chunk/formulary citations, and $y_{\text{final}}$ is the grounded output.

---

## 3. Relational EHR Schema & Longitudinal Persistence

Structured patient records are persisted in a local SQLite database (`data/healthcare_mvp.db`) normalized across four foreign-key-linked tables:

1. `patients` (`patient_id` PK, `full_name`, `age`, `sex`, `blood_group`, `chronic_conditions`, `created_at`)
2. `patient_allergies` (`allergy_id` PK, `patient_id` FK, `allergen`, `reaction_severity`, `notes`)
3. `medications` (`med_id` PK, `patient_id` FK, `drug_name`, `active_salt`, `dosage_schedule`, `status`, `source`, `prescribed_date`)
4. `triage_encounters` (`encounter_id` PK, `patient_id` FK, `raw_symptoms_summary`, `urgency_level`, `soap_note_json`, `safety_flags_triggered`, `created_at`)

During patient symptom intake, `symptom_intake_node` uses constrained JSON generation (`SymptomExtractionSchema`) to synthesize a four-part SOAP record (`Subjective`, `Objective`, `Assessment`, `Plan`) and persists it atomically to `triage_encounters`, enabling immediate retrospective visibility in the physician EHR workflow.

---

## 4. Dual-Partitioned Hybrid RAG with Reciprocal Rank Fusion

To eliminate both cross-patient privacy leakage and look-alike/brand-alias retrieval errors, the retrieval subsystem (`DualMedicalRAG`) physically separates clinical corpora into two independent indices:

- **RAG Engine A (Global Drug & Clinical Knowledge Base):** Stores section-tagged drug monographs (`indications`, `contraindications`) enriched with generic salts, brand aliases (e.g., *Brufen 400*, *Novamox 500*, *Dolo 650*), and formulary provenance (`WHO / CDSCO Drug Formulary`).
- **RAG Engine B (Patient-Isolated Longitudinal Memory):** Stores encounter notes tagged with `patient_id`. Before any lexical statistics or vector similarities are evaluated, Engine B enforces strict metadata partitioning:
  $$\mathcal{D}_{p} = \{ d \in \mathcal{D}_{\text{notes}} \mid d.\text{patient\_id} = p_{\text{id}} \}$$
  guaranteeing zero cross-patient context or inverse-document-frequency (IDF) leakage.

### 4.1 Hybrid Sparse + Dense Scoring & Reciprocal Rank Fusion (RRF)

For any query $q$ over a target corpus partition $\mathcal{D}$ (either Engine A or patient-filtered $\mathcal{D}_p$), retrieval fuses exact lexical matching and semantic dense similarity:

1. **Sparse Lexical Retrieval (`BM25Okapi`):**  
   Documents and queries are normalized via lowercase alphanumeric tokenization $t(\cdot)$. Lexical relevance is scored using Okapi BM25:
   $$\text{BM25}(q, d) = \sum_{w \in t(q)} \text{IDF}(w) \cdot \frac{f(w, d) \cdot (k_1 + 1)}{f(w, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
   Only documents exhibiting strictly positive lexical overlap ($\text{BM25}(q, d) > 0$) receive a lexical rank $r_{\text{BM25}}(d, q) \in \{1, 2, \dots\}$ to prevent arbitrary zero-score tie-breaking on purely semantic queries.

2. **Dense Semantic Similarity (`BAAI/bge-small-en-v1.5`):**  
   Queries and documents are encoded into $384$-dimensional L2-normalized embeddings $\hat{\mathbf{e}}_q, \hat{\mathbf{e}}_d \in \mathbb{R}^{384}$, yielding exact cosine similarity via inner product:
   $$s_{\text{dense}}(q, d) = \hat{\mathbf{e}}_q^\top \hat{\mathbf{e}}_d$$
   Sorting $\mathcal{D}$ by $s_{\text{dense}}(q, d)$ in descending order yields dense rank $r_{\text{dense}}(d, q) \in \{1, \dots, |\mathcal{D}|\}$.

3. **Reciprocal Rank Fusion (RRF):**  
   Sparse and dense rankings are combined without requiring score calibration via RRF with smoothing parameter $k = 60$:
   $$\text{RRF}(d \mid q) = \frac{1}{k + r_{\text{dense}}(d, q)} + \mathbb{I}[\text{BM25}(q, d) > 0] \cdot \frac{1}{k + r_{\text{BM25}}(d, q)}$$

4. **Relevance & Offline Fallback Guarantees:**  
   On RAG Engine A (`require_relevance=True`), candidate chunks must satisfy $\text{BM25}(q, d) > 0 \lor s_{\text{dense}}(q, d) \ge \tau_{\text{dense}}$ ($\tau_{\text{dense}} = 0.72$); unrecognized drug names yield $\emptyset$, intentionally triggering downstream safety abstention. If the dense encoder is unavailable in an air-gapped environment without a local cache, `DualMedicalRAG` degrades gracefully to BM25-only ranking.

---

## 5. Deterministic Safety & Abstention Gating

Rather than relying on probabilistic LLM self-critique for patient safety, AgentH enforces three deterministic rule gates:

### 5.1 Gate 1: Pre-LLM Emergency Red-Flag Interception
In `supervisor_node`, prior to any neural inference, the lowercased input $m_{\text{low}}$ is matched against a curated set of high-acuity symptom phrases $\mathcal{K}_{\text{emerg}}$ (e.g., *chest pain*, *difficulty breathing*, *shortness of breath*, *unconscious*, *slurred speech*, *face drooping*, *severe bleeding*, *suicidal*, *anaphylaxis*, *swelling of throat*):
$$\mathbb{I}_{\text{emerg}}(m) = \mathbb{I}\left[\exists\, \kappa \in \mathcal{K}_{\text{emerg}} : \kappa \subseteq m_{\text{low}}\right]$$
When $\mathbb{I}_{\text{emerg}}(m) = 1$, execution bypasses all LLM agents and routes directly to `emergency_node`, issuing immediate emergency triage instructions.

### 5.2 Gate 2: Brand-to-Salt Normalization & EHR Cross-Verification
In `safety_verifier_node`, each extracted medication $u \in \mathcal{M}_{\text{ext}}$ is normalized via a deterministic brand-to-salt-and-class dictionary $\phi: u \mapsto (\text{salt}(u), \text{class}(u))$ (terminating on first canonical key match to avoid duplicate alerts on compound labels such as `"Brufen 400 (Ibuprofen)"`). Let $\mathcal{A}_p$ denote the patient's SQL allergy set, $\mathcal{C}_p$ their SQL chronic conditions, and $\mathcal{N}_p$ their Engine B longitudinal notes. Deterministic safety predicates evaluate:

- **Allergy Conflict Predicate:**
  $$\text{Alert}_{\text{allergy}}(u, p) \iff \text{class}(u) \in \mathcal{A}_p \;\lor\; \text{salt}(u) \in \mathcal{A}_p$$
  *(e.g., mapping `Novamox 500` $\to$ `Amoxicillin` $\to$ `Penicillin` class triggers a severe allergy alert against `PAT_1001`'s documented `Penicillin` allergy).*

- **Drug–Disease Contraindication Predicate:**
  $$\text{Alert}_{\text{contra}}(u, p) \iff \big(\text{class}(u) = \text{NSAID}\big) \;\land\; \big(\text{``gastritis''} \in \mathcal{C}_p \;\lor\; \text{``avoid nsaids''} \in \mathcal{N}_p\big)$$
  *(e.g., mapping `Brufen 400 (Ibuprofen)` $\to$ `NSAID` triggers a contraindication warning against `PAT_1001`'s `Mild Gastritis` and August 2026 Gastroenterology note).*

### 5.3 Gate 3: Unverified Medication Abstention
If the pipeline traverses `vision_rx` and RAG Engine A returns $\mathcal{C}_{\text{drug}} = \emptyset$, `safety_verifier_node` suppresses monograph synthesis and returns a mandatory clinical abstention warning directing the patient to consult a licensed physician or pharmacist.

---

## 6. Dual-Portal Clinical Interface & Workflow Walkthrough

To operationalize the dual-loop architecture for both stakeholders without exposing Protected Health Information (PHI) to cloud APIs, **AgentH** exposes a local FastAPI service (`app.py`) backed by a light-themed dual-portal web interface (`web/index.html`, `web/styles.css`, `web/app.js`) synchronized over a shared `patient_id` selector (`PAT_1001`–`PAT_1004`):

1. **Patient Intake & Multimodal Rx Scanning Loop (`POST /api/chat`):**
   - A patient enters free-text symptoms or attaches a medicine strip photograph via drag-and-drop or file upload (`multipart/form-data`). Uploaded images are staged locally in `data/uploads/`, invoked through the compiled LangGraph state machine (`graph.invoke`), and unlinked immediately upon completion.
   - *Symptom Intake Path:* `symptom_intake_node` extracts structured symptoms (`qwen2.5:7b`), persists a 4-part SOAP record (`Subjective`, `Objective`, `Assessment`, `Plan`) into SQLite `triage_encounters`, and returns the grounded response alongside per-turn latency (`latency_ms`), route badge (`symptom_intake`), and RAG Engine B citations.
   - *Emergency & Vision Rx Paths:* High-acuity utterances short-circuit via `supervisor_node` $\to$ `emergency_node` in `~1.6 ms`, while medicine photos pass through `vision_rx_node` (`qwen2.5vl:7b` $\to$ `minicpm-v` fallback) and `safety_verifier_node`, surfacing color-coded crimson/amber contraindication banners and WHO/CDSCO formulary citations.
2. **Physician Longitudinal EHR Synchronization (`GET /api/patient/{patient_id}`):**
   - Immediately following any patient interaction—or upon switching to the **Doctor EHR Dashboard** tab—the client queries `/api/patient/{patient_id}` to pull the patient's SQL demographics, chronic conditions, severity-badged allergies, active medications, isolated RAG Engine B longitudinal notes, and newly persisted AI triage SOAP encounters into a unified clinical view.
