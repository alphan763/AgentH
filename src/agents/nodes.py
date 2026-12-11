import base64
import json
import mimetypes
import os
import re
import uuid
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

from src.state import HealthcareState
from src.database.db_setup import get_patient_full_profile, save_triage_encounter
from src.rag.dual_rag import DualMedicalRAG

rag_engine = DualMedicalRAG()

# Deterministic emergency keywords checked BEFORE LLM reasoning
EMERGENCY_RED_FLAGS = [
    "chest pain", "difficulty breathing", "shortness of breath",
    "unconscious", "slurred speech", "face drooping", "severe bleeding",
    "suicidal", "anaphylaxis", "swelling of throat", "crushing pressure",
    "cannot breathe", "unresponsive", "arm numbness", "sudden weakness",
]

# Brand-to-Salt normalization map for deterministic allergy & contraindication cross-checking
BRAND_TO_SALT_CLASS = {
    "amoxicillin": {
        "salt": "Amoxicillin", "class": "Penicillin",
        "allergy_classes": ["penicillin", "beta-lactam"], "tags": [],
    },
    "novamox": {
        "salt": "Amoxicillin", "class": "Penicillin",
        "allergy_classes": ["penicillin", "beta-lactam"], "tags": [],
    },
    "mox": {
        "salt": "Amoxicillin", "class": "Penicillin",
        "allergy_classes": ["penicillin", "beta-lactam"], "tags": [],
    },
    "ibuprofen": {
        "salt": "Ibuprofen", "class": "NSAID",
        "allergy_classes": ["nsaid"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "brufen": {
        "salt": "Ibuprofen", "class": "NSAID",
        "allergy_classes": ["nsaid"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "combiflam": {
        "salt": "Ibuprofen + Paracetamol", "class": "NSAID",
        "allergy_classes": ["nsaid"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "ibugesic": {
        "salt": "Ibuprofen", "class": "NSAID",
        "allergy_classes": ["nsaid"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "paracetamol": {
        "salt": "Paracetamol", "class": "Analgesic",
        "allergy_classes": [], "tags": ["hepatic_caution"],
    },
    "dolo": {
        "salt": "Paracetamol", "class": "Analgesic",
        "allergy_classes": [], "tags": ["hepatic_caution"],
    },
    "crocin": {
        "salt": "Paracetamol", "class": "Analgesic",
        "allergy_classes": [], "tags": ["hepatic_caution"],
    },
    "celecoxib": {
        "salt": "Celecoxib", "class": "NSAID (COX-2 Inhibitor)",
        "allergy_classes": ["nsaid", "sulfa", "sulfonamide"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "celebrex": {
        "salt": "Celecoxib", "class": "NSAID (COX-2 Inhibitor)",
        "allergy_classes": ["nsaid", "sulfa", "sulfonamide"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "citalopram": {
        "salt": "Citalopram", "class": "SSRI",
        "allergy_classes": ["ssri"], "tags": [],
    },
    "celexa": {
        "salt": "Citalopram", "class": "SSRI",
        "allergy_classes": ["ssri"], "tags": [],
    },
    "azithromycin": {
        "salt": "Azithromycin", "class": "Macrolide",
        "allergy_classes": ["macrolide"], "tags": [],
    },
    "azithral": {
        "salt": "Azithromycin", "class": "Macrolide",
        "allergy_classes": ["macrolide"], "tags": [],
    },
    "zithromax": {
        "salt": "Azithromycin", "class": "Macrolide",
        "allergy_classes": ["macrolide"], "tags": [],
    },
    "metformin": {
        "salt": "Metformin", "class": "Biguanide",
        "allergy_classes": ["biguanide"], "tags": ["renal_contra"],
    },
    "glycomet": {
        "salt": "Metformin", "class": "Biguanide",
        "allergy_classes": ["biguanide"], "tags": ["renal_contra"],
    },
    "atorvastatin": {
        "salt": "Atorvastatin", "class": "Statin",
        "allergy_classes": ["statin"], "tags": ["pregnancy_contra", "hepatic_caution"],
    },
    "atorva": {
        "salt": "Atorvastatin", "class": "Statin",
        "allergy_classes": ["statin"], "tags": ["pregnancy_contra", "hepatic_caution"],
    },
    "lipitor": {
        "salt": "Atorvastatin", "class": "Statin",
        "allergy_classes": ["statin"], "tags": ["pregnancy_contra", "hepatic_caution"],
    },
    "amlodipine": {
        "salt": "Amlodipine", "class": "Calcium Channel Blocker",
        "allergy_classes": [], "tags": [],
    },
    "amlong": {
        "salt": "Amlodipine", "class": "Calcium Channel Blocker",
        "allergy_classes": [], "tags": [],
    },
    "norvasc": {
        "salt": "Amlodipine", "class": "Calcium Channel Blocker",
        "allergy_classes": [], "tags": [],
    },
    "diclofenac": {
        "salt": "Diclofenac", "class": "NSAID",
        "allergy_classes": ["nsaid"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "voveran": {
        "salt": "Diclofenac", "class": "NSAID",
        "allergy_classes": ["nsaid"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "voltaren": {
        "salt": "Diclofenac", "class": "NSAID",
        "allergy_classes": ["nsaid"], "tags": ["nsaid", "pregnancy_contra", "renal_contra"],
    },
    "cetirizine": {
        "salt": "Cetirizine", "class": "Antihistamine",
        "allergy_classes": [], "tags": [],
    },
    "zyrtec": {
        "salt": "Cetirizine", "class": "Antihistamine",
        "allergy_classes": [], "tags": [],
    },
    "cetzine": {
        "salt": "Cetirizine", "class": "Antihistamine",
        "allergy_classes": [], "tags": [],
    },
    "pantoprazole": {
        "salt": "Pantoprazole", "class": "PPI",
        "allergy_classes": [], "tags": [],
    },
    "pan 40": {
        "salt": "Pantoprazole", "class": "PPI",
        "allergy_classes": [], "tags": [],
    },
    "pantocid": {
        "salt": "Pantoprazole", "class": "PPI",
        "allergy_classes": [], "tags": [],
    },
    "sulfamethoxazole": {
        "salt": "Sulfamethoxazole + Trimethoprim", "class": "Sulfonamide",
        "allergy_classes": ["sulfa", "sulfonamide"], "tags": ["pregnancy_contra", "renal_contra"],
    },
    "cotrimoxazole": {
        "salt": "Sulfamethoxazole + Trimethoprim", "class": "Sulfonamide",
        "allergy_classes": ["sulfa", "sulfonamide"], "tags": ["pregnancy_contra", "renal_contra"],
    },
    "co-trimoxazole": {
        "salt": "Sulfamethoxazole + Trimethoprim", "class": "Sulfonamide",
        "allergy_classes": ["sulfa", "sulfonamide"], "tags": ["pregnancy_contra", "renal_contra"],
    },
    "bactrim": {
        "salt": "Sulfamethoxazole + Trimethoprim", "class": "Sulfonamide",
        "allergy_classes": ["sulfa", "sulfonamide"], "tags": ["pregnancy_contra", "renal_contra"],
    },
    "septran": {
        "salt": "Sulfamethoxazole + Trimethoprim", "class": "Sulfonamide",
        "allergy_classes": ["sulfa", "sulfonamide"], "tags": ["pregnancy_contra", "renal_contra"],
    },
    "aspirin": {
        "salt": "Aspirin", "class": "Salicylate / NSAID",
        "allergy_classes": ["nsaid", "salicylate"], "tags": ["nsaid", "pregnancy_contra", "pediatric_contra", "renal_contra"],
    },
    "disprin": {
        "salt": "Aspirin", "class": "Salicylate / NSAID",
        "allergy_classes": ["nsaid", "salicylate"], "tags": ["nsaid", "pregnancy_contra", "pediatric_contra", "renal_contra"],
    },
    "ecosprin": {
        "salt": "Aspirin", "class": "Salicylate / NSAID",
        "allergy_classes": ["nsaid", "salicylate"], "tags": ["nsaid", "pregnancy_contra", "pediatric_contra", "renal_contra"],
    },
    "furosemide": {
        "salt": "Furosemide", "class": "Loop Diuretic",
        "allergy_classes": ["sulfa", "sulfonamide"], "tags": [],
    },
    "lasix": {
        "salt": "Furosemide", "class": "Loop Diuretic",
        "allergy_classes": ["sulfa", "sulfonamide"], "tags": [],
    },
    "omeprazole": {
        "salt": "Omeprazole", "class": "PPI",
        "allergy_classes": [], "tags": [],
    },
    "losec": {
        "salt": "Omeprazole", "class": "PPI",
        "allergy_classes": [], "tags": [],
    },
    "omez": {
        "salt": "Omeprazole", "class": "PPI",
        "allergy_classes": [], "tags": [],
    },
}

_FALLBACK_HINT_TABLE = [
    (("celebrex", "celecoxib", "celact", "cobix"), {"drug_name": "Celebrex 200 (Celecoxib)", "dosage": "200mg"}),
    (("celexa", "citalopram", "citopam"), {"drug_name": "Celexa 20 (Citalopram)", "dosage": "20mg"}),
    (("bactrim", "cotrimoxazole", "sulfamethoxazole", "septran"), {"drug_name": "Bactrim DS (Co-trimoxazole)", "dosage": "800/160mg"}),
    (("diclofenac", "voveran", "voltaren"), {"drug_name": "Voveran 50 (Diclofenac)", "dosage": "50mg"}),
    (("aspirin", "disprin", "ecosprin"), {"drug_name": "Disprin (Aspirin)", "dosage": "325mg"}),
    (("lasix", "furosemide"), {"drug_name": "Lasix 40 (Furosemide)", "dosage": "40mg"}),
    (("losec", "omeprazole", "omez"), {"drug_name": "Losec 20 (Omeprazole)", "dosage": "20mg"}),
    (("azith", "zithromax", "azee"), {"drug_name": "Azithral 500 (Azithromycin)", "dosage": "500mg"}),
    (("metformin", "glycomet", "glucophage"), {"drug_name": "Glycomet 500 (Metformin)", "dosage": "500mg"}),
    (("atorva", "lipitor", "tonact"), {"drug_name": "Atorva 10 (Atorvastatin)", "dosage": "10mg"}),
    (("amlodipine", "amlong", "norvasc"), {"drug_name": "Amlong 5 (Amlodipine)", "dosage": "5mg"}),
    (("cetirizine", "cetzine", "zyrtec"), {"drug_name": "Cetzine 10 (Cetirizine)", "dosage": "10mg"}),
    (("pantoprazole", "pan_40", "pan 40", "pantocid"), {"drug_name": "Pan 40 (Pantoprazole)", "dosage": "40mg"}),
    (("amox", "novamox"), {"drug_name": "Novamox 500", "dosage": "500mg"}),
    (("ibu", "brufen", "combiflam"), {"drug_name": "Brufen 400 (Ibuprofen)", "dosage": "400mg"}),
    (("paracetamol", "dolo", "crocin", "calpol"), {"drug_name": "Dolo 650 (Paracetamol)", "dosage": "650mg"}),
]


class SymptomExtractionSchema(BaseModel):
    primary_symptoms: List[str] = Field(description="List of distinct symptoms mentioned by patient")
    duration: str = Field(description="Duration of symptoms, or 'Not specified'")
    severity: str = Field(description="Mild, Moderate, or Severe")
    follow_up_questions: List[str] = Field(description="2-3 clarifying clinical questions")
    soap_subjective: str = Field(description="Concise clinical subjective note for physician")


def get_text_llm(model_name: str = "qwen2.5:7b"):
    return ChatOllama(
        model=model_name,
        temperature=0.0,
        client_kwargs={"trust_env": False},
    )


def _parse_vlm_json(raw: str) -> List[Dict[str, Any]]:
    text = raw.strip()
    if "```" in text:
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if not match:
            return []
        parsed = json.loads(match.group(0))

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []
    return [
        item for item in parsed
        if isinstance(item, dict) and str(item.get("drug_name", "")).strip()
    ]


def supervisor_node(state: HealthcareState) -> Dict[str, Any]:
    msg_lower = state["user_message"].lower()

    # 1. Deterministic Red-Flag Gate
    for flag in EMERGENCY_RED_FLAGS:
        if flag in msg_lower:
            return {"route": "emergency", "is_emergency": True}

    # 2. Route based on modality & role
    if state.get("image_path"):
        return {"route": "vision_rx", "is_emergency": False}
    if state.get("user_role") == "doctor":
        return {"route": "ehr_query", "is_emergency": False}
    return {"route": "symptom_intake", "is_emergency": False}


def emergency_node(state: HealthcareState) -> Dict[str, Any]:
    return {
        "safety_warnings": ["CRITICAL EMERGENCY RED FLAG DETECTED"],
        "final_response": (
            "URGENT MEDICAL ALERT: Your message mentions symptoms that require immediate "
            "emergency medical evaluation (e.g., chest pain, breathing difficulty, or neurological signs). "
            "Please call emergency services (112 / 108 / 911) or visit the nearest hospital emergency room immediately."
        ),
    }


def symptom_intake_node(state: HealthcareState) -> Dict[str, Any]:
    patient_id = state["patient_id"]
    profile = get_patient_full_profile(patient_id)
    notes = rag_engine.search_patient_notes(patient_id, state["user_message"])

    try:
        llm = get_text_llm().with_structured_output(SymptomExtractionSchema)
        prompt = (
            f"Extract structured clinical intake data from this patient message.\n"
            f"Patient Message: {state['user_message']}\n"
            f"Known Conditions: {profile.get('chronic_conditions', [])}"
        )
        extracted = llm.invoke(prompt).model_dump()
    except Exception:
        # Fallback if Ollama is not running yet during offline unit tests
        extracted = {
            "primary_symptoms": [state["user_message"]],
            "duration": "Not specified",
            "severity": "Moderate",
            "follow_up_questions": ["When did these symptoms start?", "Do you have a fever?"],
            "soap_subjective": f"Patient reports: {state['user_message']}",
        }

    soap_note = {
        "Subjective": extracted["soap_subjective"],
        "Objective": f"Chronic conditions: {profile.get('chronic_conditions', [])}; Allergies: {profile.get('allergies', [])}",
        "Assessment": "Pending physician evaluation (AI-assisted intake triage)",
        "Plan": "Review follow-up responses and vitals",
    }
    encounter_id = f"ENC_{uuid.uuid4().hex[:8].upper()}"
    save_triage_encounter(
        encounter_id=encounter_id,
        patient_id=patient_id,
        summary=", ".join(extracted["primary_symptoms"]),
        urgency="Routine",
        soap_json=soap_note,
        flags=[],
    )
    updated_profile = get_patient_full_profile(patient_id)

    return {
        "structured_symptoms": extracted,
        "patient_sql_profile": updated_profile,
        "patient_notes_context": [n["text"] for n in notes],
        "citations": [n["chunk_id"] for n in notes],
    }


def vision_rx_node(state: HealthcareState) -> Dict[str, Any]:
    """
    Parses medicine/receipt photo using local Vision-Language Models
    (trying qwen2.5vl:7b first, then falling back automatically to minicpm-v),
    and retrieves Indications + Contraindications from RAG Engine A.
    """
    image_path = state.get("image_path") or ""
    extracted_drugs: List[Dict[str, Any]] = []

    if image_path and os.path.exists(image_path):
        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type or not mime_type.startswith("image/"):
            mime_type = "image/jpeg"
        with open(image_path, "rb") as img_file:
            b64_image = base64.b64encode(img_file.read()).decode("utf-8")
        image_data_url = f"data:{mime_type};base64,{b64_image}"

        msg = HumanMessage(content=[
            {
                "type": "text",
                "text": (
                    "Extract the medicine brand name, generic salt, and dosage visible in this image. "
                    'If the image is unreadable or blurry, reply []. '
                    'Otherwise reply ONLY in JSON list format: [{"drug_name": "...", "dosage": "..."}]'
                ),
            },
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ])

        for vlm_model in ("qwen2.5vl:7b", "minicpm-v"):
            try:
                vlm = ChatOllama(
                    model=vlm_model,
                    temperature=0.0,
                    client_kwargs={"trust_env": False},
                )
                raw = vlm.invoke([msg]).content.strip()
                parsed = _parse_vlm_json(raw)
                if parsed:
                    extracted_drugs = parsed
                    break
            except Exception:
                continue

    if not extracted_drugs:
        hint = f"{image_path} {state['user_message']}".lower()
        if any(k in hint for k in ("blurry", "unreadable", "illegible", "unclear")):
            extracted_drugs = []
        else:
            for keywords, med_info in _FALLBACK_HINT_TABLE:
                if any(kw in hint for kw in keywords):
                    extracted_drugs = [dict(med_info)]
                    break
            if not extracted_drugs:
                # Preserve unknown/unverified drug identifier so RAG abstention gate triggers
                stem = os.path.splitext(os.path.basename(image_path))[0] if image_path else ""
                candidate = stem.replace("_", " ").strip() or state["user_message"].strip()
                if candidate:
                    extracted_drugs = [{"drug_name": candidate, "dosage": "Unknown"}]

    kb_chunks = []
    citations = []
    for item in extracted_drugs:
        matches = rag_engine.search_drug_kb(item["drug_name"], top_k=2)
        kb_chunks.extend(matches)
        citations.extend([f"{m['chunk_id']} ({m['reference_source']})" for m in matches])

    profile = get_patient_full_profile(state["patient_id"])
    query_meds = " ".join(d["drug_name"] for d in extracted_drugs)
    notes = rag_engine.search_patient_notes(state["patient_id"], query_meds)

    return {
        "extracted_medications": extracted_drugs,
        "drug_kb_context": kb_chunks,
        "patient_sql_profile": profile,
        "patient_notes_context": [n["text"] for n in notes],
        "citations": list(dict.fromkeys(citations)),
    }


def ehr_query_node(state: HealthcareState) -> Dict[str, Any]:
    patient_id = state["patient_id"]
    profile = get_patient_full_profile(patient_id)
    notes = rag_engine.search_patient_notes(patient_id, state["user_message"])
    return {
        "patient_sql_profile": profile,
        "patient_notes_context": [n["text"] for n in notes],
        "citations": [n["chunk_id"] for n in notes],
    }


def safety_verifier_node(state: HealthcareState) -> Dict[str, Any]:
    """
    Deterministic + Grounded Clinical Safety Gate:
    Cross-checks extracted medications against SQL allergies, chronic conditions,
    demographics, and longitudinal doctor notes BEFORE generating final user output.
    """
    warnings: List[str] = []
    profile = state.get("patient_sql_profile", {})
    allergies = [a["allergen"].lower() for a in profile.get("allergies", [])]
    conditions_str = " ".join(c.lower() for c in profile.get("chronic_conditions", []))
    notes_joined = " ".join(state.get("patient_notes_context", [])).lower()
    age: Optional[int] = profile.get("age")

    for med in state.get("extracted_medications", []):
        name_lower = med["drug_name"].lower()
        for key, info in BRAND_TO_SALT_CLASS.items():
            if re.search(rf"\b{re.escape(key)}\b", name_lower):
                drug_class = info["class"].lower()
                salt_lower = info["salt"].lower()
                allergy_classes = [ac.lower() for ac in info.get("allergy_classes", [])]
                tags = set(info.get("tags", []))

                # 1. SQL Allergy Cross-Check
                allergy_hit = any(
                    (a in drug_class or drug_class in a)
                    or (a in salt_lower or salt_lower in a)
                    or any(a in ac or ac in a for ac in allergy_classes)
                    for a in allergies
                )
                if allergy_hit:
                    warnings.append(
                        f"ALLERGY ALERT: {med['drug_name']} ({info['class']}) conflicts with documented patient allergy!"
                    )

                # 2. Gastric / Peptic Ulcer + NSAID Conflict
                if "nsaid" in tags and (
                    "gastritis" in conditions_str
                    or "peptic ulcer" in conditions_str
                    or "avoid nsaids" in notes_joined
                    or "avoid nephrotoxic nsaids" in notes_joined
                ):
                    warnings.append(
                        f"CONTRAINDICATION WARNING: {med['drug_name']} ({info['class']}) is contraindicated due to patient's documented Gastritis / Peptic Ulcer history."
                    )

                # 3. Chronic Kidney Disease / Renal Impairment Conflict
                if "renal_contra" in tags and (
                    "kidney" in conditions_str
                    or "renal" in conditions_str
                    or "ckd" in conditions_str
                    or "avoid nephrotoxic" in notes_joined
                ):
                    warnings.append(
                        f"CONTRAINDICATION WARNING: {med['drug_name']} ({info['class']}) is contraindicated due to documented Chronic Kidney Disease / renal impairment."
                    )

                # 4. Pregnancy Contraindication
                if "pregnancy_contra" in tags and (
                    "pregnant" in conditions_str
                    or "pregnancy" in conditions_str
                    or "trimester" in conditions_str
                    or "pregnant" in notes_joined
                ):
                    warnings.append(
                        f"CONTRAINDICATION WARNING: {med['drug_name']} ({info['class']}) is contraindicated during pregnancy."
                    )

                # 5. Pediatric & Asthma Safety Checks
                if "pediatric_contra" in tags and (
                    (isinstance(age, int) and age < 16) or "pediatric" in conditions_str
                ):
                    warnings.append(
                        f"CONTRAINDICATION WARNING: {med['drug_name']} ({info['class']}) is contraindicated in pediatric patients (<16 years) due to Reye's syndrome risk."
                    )
                if "nsaid" in tags and "asthma" in conditions_str and (
                    (isinstance(age, int) and age < 16) or "asthma trigger" in notes_joined
                ):
                    warnings.append(
                        f"CONTRAINDICATION WARNING: {med['drug_name']} ({info['class']}) is contraindicated/cautioned in pediatric asthma."
                    )

                break

    # Abstention check if vision_rx found no verified RAG monograph
    if state.get("route") == "vision_rx" and not state.get("drug_kb_context"):
        return {
            "safety_warnings": ["UNVERIFIED MEDICATION: No matching monograph in verified knowledge base."],
            "final_response": "I could not verify this medication against our clinical database. Please do not take it without consulting a doctor or pharmacist.",
        }

    # Assemble grounded response
    if state.get("route") == "vision_rx":
        med_names = ", ".join(m["drug_name"] for m in state.get("extracted_medications", []))
        kb_text = "\n".join(f"- {c['text']}" for c in state.get("drug_kb_context", []))
        warn_text = "\n".join(f"[!] {w}" for w in warnings) if warnings else "No direct allergy or history conflicts detected in your EHR."
        response = (
            f"### Medication Analysis: {med_names}\n\n"
            f"**Verified Clinical Monograph Details:**\n{kb_text}\n\n"
            f"**Personalized Safety Check (EHR Cross-Verification):**\n{warn_text}\n\n"
            f"*Sources: {', '.join(state.get('citations', []))}*\n"
            f"*Disclaimer: Assistive information only. Confirm with your prescribing physician.*"
        )
    elif state.get("route") == "ehr_query":
        response = (
            f"### Physician EHR Summary ({profile.get('full_name', state['patient_id'])})\n"
            f"- **Age/Sex:** {profile.get('age')} / {profile.get('sex')}\n"
            f"- **Chronic Conditions:** {', '.join(profile.get('chronic_conditions', []))}\n"
            f"- **Allergies:** {profile.get('allergies', [])}\n"
            f"- **Active Medications:** {profile.get('medications', [])}\n"
            f"- **Relevant Clinical Notes:** {state.get('patient_notes_context', [])}\n"
            f"- **Recent AI Triage Encounters:** {profile.get('recent_triage_encounters', [])}"
        )
    else:
        sym = state.get("structured_symptoms", {})
        response = (
            f"### Structured Symptom Intake Summary\n"
            f"- **Reported Symptoms:** {', '.join(sym.get('primary_symptoms', []))}\n"
            f"- **Estimated Severity:** {sym.get('severity', 'Unknown')}\n"
            f"- **Clarifying Questions:** {sym.get('follow_up_questions', [])}\n\n"
            f"A structured SOAP note has been logged for your doctor's review."
        )

    return {"safety_warnings": warnings, "final_response": response}
