import sqlite3
import json
import os
from typing import Dict, Any, List

DB_PATH = os.path.join(os.path.dirname(__file__), "../../data/healthcare_mvp.db")

SEED_PATIENTS = [
    {
        "patient_id": "PAT_1001",
        "full_name": "Aarav Sharma",
        "age": 42,
        "sex": "M",
        "blood_group": "B+",
        "chronic_conditions": ["Mild Gastritis", "Type 2 Diabetes"],
        "allergies": [
            ("Penicillin", "Severe", "Developed generalized urticaria in 2022"),
        ],
        "medications": [
            ("Metformin 500mg", "Metformin Hydrochloride", "1-0-1 after meals", "Active", "Doctor_EHR", "2026-06-10"),
            ("Pantoprazole 40mg", "Pantoprazole", "1-0-0 before breakfast", "Active", "Doctor_EHR", "2026-08-14"),
        ],
    },
    {
        "patient_id": "PAT_1002",
        "full_name": "Meera Nair",
        "age": 29,
        "sex": "F",
        "blood_group": "O+",
        "chronic_conditions": ["Third-Trimester Pregnancy (32 weeks)", "Iron Deficiency Anemia"],
        "allergies": [
            ("Sulfonamide", "Moderate", "Maculopapular rash after Co-trimoxazole (Bactrim DS) in May 2026"),
        ],
        "medications": [
            ("Ferrous Sulfate 200mg", "Ferrous Sulfate", "0-1-0 after lunch", "Active", "Doctor_EHR", "2026-11-05"),
        ],
    },
    {
        "patient_id": "PAT_1003",
        "full_name": "Rajesh Verma",
        "age": 67,
        "sex": "M",
        "blood_group": "A+",
        "chronic_conditions": ["Chronic Kidney Disease (Stage 3b)", "Peptic Ulcer History", "Hypertension"],
        "allergies": [
            ("Codeine", "Mild", "Severe nausea and dizziness reported in 2023"),
        ],
        "medications": [
            ("Amlodipine 5mg", "Amlodipine", "1-0-0 morning", "Active", "Doctor_EHR", "2026-07-03"),
            ("Pantoprazole 40mg", "Pantoprazole", "1-0-0 before breakfast", "Active", "Doctor_EHR", "2026-07-03"),
            ("Atorvastatin 10mg", "Atorvastatin", "0-0-1 bedtime", "Active", "Doctor_EHR", "2026-07-03"),
        ],
    },
    {
        "patient_id": "PAT_1004",
        "full_name": "Ananya Rao",
        "age": 8,
        "sex": "F",
        "blood_group": "AB+",
        "chronic_conditions": ["Pediatric Patient (Age 8)", "Mild Intermittent Asthma", "Seasonal Allergic Rhinitis"],
        "allergies": [],
        "medications": [
            ("Cetirizine 5mg", "Cetirizine Hydrochloride", "0-0-1 bedtime as needed", "Active", "Doctor_EHR", "2026-11-20"),
        ],
    },
]


def init_db(db_path: str = DB_PATH):
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.executescript("""
    CREATE TABLE IF NOT EXISTS patients (
        patient_id TEXT PRIMARY KEY,
        full_name TEXT NOT NULL,
        age INTEGER NOT NULL,
        sex TEXT CHECK(sex IN ('M', 'F', 'Other')),
        blood_group TEXT,
        chronic_conditions TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS patient_allergies (
        allergy_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT NOT NULL,
        allergen TEXT NOT NULL,
        reaction_severity TEXT CHECK(reaction_severity IN ('Mild', 'Moderate', 'Severe')),
        notes TEXT,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
    );

    CREATE TABLE IF NOT EXISTS medications (
        med_id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT NOT NULL,
        drug_name TEXT NOT NULL,
        active_salt TEXT NOT NULL,
        dosage_schedule TEXT,
        status TEXT CHECK(status IN ('Active', 'Completed', 'Discontinued')),
        source TEXT CHECK(source IN ('Doctor_EHR', 'Patient_Photo_Scan')),
        prescribed_date DATE,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
    );

    CREATE TABLE IF NOT EXISTS triage_encounters (
        encounter_id TEXT PRIMARY KEY,
        patient_id TEXT NOT NULL,
        raw_symptoms_summary TEXT NOT NULL,
        urgency_level TEXT CHECK(urgency_level IN ('Emergency', 'Urgent', 'Routine')),
        soap_note_json TEXT NOT NULL,
        safety_flags_triggered TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
    );
    """)

    # Idempotently seed PAT_1001 through PAT_1004 for multi-patient safety & EHR testing
    for pat in SEED_PATIENTS:
        cur.execute("SELECT 1 FROM patients WHERE patient_id = ?", (pat["patient_id"],))
        if cur.fetchone() is None:
            cur.execute(
                "INSERT INTO patients (patient_id, full_name, age, sex, blood_group, chronic_conditions) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    pat["patient_id"],
                    pat["full_name"],
                    pat["age"],
                    pat["sex"],
                    pat["blood_group"],
                    json.dumps(pat["chronic_conditions"]),
                ),
            )
            for allergen, severity, notes in pat["allergies"]:
                cur.execute(
                    "INSERT INTO patient_allergies (patient_id, allergen, reaction_severity, notes) VALUES (?, ?, ?, ?)",
                    (pat["patient_id"], allergen, severity, notes),
                )
            for drug_name, active_salt, dosage_schedule, status, source, prescribed_date in pat["medications"]:
                cur.execute(
                    "INSERT INTO medications (patient_id, drug_name, active_salt, dosage_schedule, status, source, prescribed_date) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (pat["patient_id"], drug_name, active_salt, dosage_schedule, status, source, prescribed_date),
                )

    conn.commit()
    conn.close()


def get_patient_full_profile(patient_id: str, db_path: str = DB_PATH) -> Dict[str, Any]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
    patient = cur.fetchone()
    if not patient:
        conn.close()
        return {"error": f"Patient {patient_id} not found"}

    cur.execute("SELECT allergen, reaction_severity, notes FROM patient_allergies WHERE patient_id = ?", (patient_id,))
    allergies = [dict(row) for row in cur.fetchall()]

    cur.execute("SELECT drug_name, active_salt, dosage_schedule, status, prescribed_date FROM medications WHERE patient_id = ?", (patient_id,))
    meds = [dict(row) for row in cur.fetchall()]

    cur.execute("SELECT encounter_id, urgency_level, soap_note_json, created_at FROM triage_encounters WHERE patient_id = ? ORDER BY created_at DESC LIMIT 5", (patient_id,))
    encounters = [dict(row) for row in cur.fetchall()]

    conn.close()
    profile = dict(patient)
    profile["chronic_conditions"] = json.loads(profile["chronic_conditions"] or "[]")
    profile["allergies"] = allergies
    profile["medications"] = meds
    profile["recent_triage_encounters"] = encounters
    return profile


def save_triage_encounter(encounter_id: str, patient_id: str, summary: str, urgency: str, soap_json: Dict[str, Any], flags: List[str], db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        "INSERT OR REPLACE INTO triage_encounters (encounter_id, patient_id, raw_symptoms_summary, urgency_level, soap_note_json, safety_flags_triggered) VALUES (?, ?, ?, ?, ?, ?)",
        (encounter_id, patient_id, summary, urgency, json.dumps(soap_json), json.dumps(flags))
    )
    conn.commit()
    conn.close()
