from typing import TypedDict, Optional, List, Dict, Any

class HealthcareState(TypedDict):
    # User & Input Context
    user_role: str                          # "patient" or "doctor"
    patient_id: str                         # e.g., "PAT_1001"
    user_message: str                       # Raw text input
    image_path: Optional[str]               # Optional path to medicine/receipt photo

    # Routing & Intermediate Agent Outputs
    route: str                              # "symptom_intake" | "vision_rx" | "ehr_query" | "emergency"
    is_emergency: bool                      # True if deterministic red-flag triggered
    structured_symptoms: Dict[str, Any]     # Pydantic-extracted symptom profile
    extracted_medications: List[Dict[str, Any]] # Drugs parsed from photo
    drug_kb_context: List[Dict[str, Any]]   # Retrieved chunks from RAG Engine A
    patient_sql_profile: Dict[str, Any]     # Allergies, chronic conditions, active meds from SQL
    patient_notes_context: List[str]        # Retrieved chunks from RAG Engine B
    safety_warnings: List[str]              # Deterministic & LLM contraindication alerts
    citations: List[str]                    # Explicit source references for faithfulness
    final_response: str                     # Grounded, role-adapted output
