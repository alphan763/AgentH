# Literature Review Matrix (Baseline References)

| Paper Title | Year / Venue | Focus Area | How Our System Extends It |
| :--- | :--- | :--- | :--- |
| **AMIE** (*Towards Conversational Diagnostic AI*) | 2025, *Nature* | Multi-turn diagnostic history-taking & simulated patient evaluation | Adapts clinical rubric evaluation while running 100% locally on edge hardware. |
| **g-AMIE** (*Physician-Centered Oversight*) | 2025, *arXiv:2507.15743* | Patient intake generating structured SOAP notes for physician oversight | Adds multimodal medicine photo verification before physician review. |
| **AgentEHR** | 2026, *arXiv:2601.13918* | Retrospective querying of longitudinal patient EHR history | Combines SQL structured queries with patient-isolated RAG notes. |
| **PhysicianBench** | 2026, *arXiv:2605.02240* | Benchmarking LLM agents on structured EHR tool calls | Provides benchmark task patterns for our Doctor EHR Query Agent. |
| **MIRAGE** | 2024, *arXiv:2410.09729* | Multimodal LLM recognition of Indian general prescriptions | Integrates VLM prescription extraction directly into allergy/contraindication checking. |
| **LLMs as Drug Information Providers** | 2024, *ACL / CL4Health* | Evaluating LLM accuracy on drug indications & contraindications | Enforces section-tagged RAG retrieval + deterministic brand-to-salt safety rules. |
