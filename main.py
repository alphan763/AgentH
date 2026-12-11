from src.database.db_setup import init_db
from src.graph import build_healthcare_graph

def run_demo():
    print("Initializing SQLite EHR Database & Dual Hybrid RAG...")
    init_db()
    app = build_healthcare_graph()

    test_scenarios = [
        {
            "title": "Scenario 1: Patient Symptom Intake (Messy Chat -> Structured SOAP)",
            "state": {
                "user_role": "patient",
                "patient_id": "PAT_1001",
                "user_message": "I have been having a throbbing headache and mild fever since yesterday evening.",
                "image_path": None
            }
        },
        {
            "title": "Scenario 2: Patient Uploads Ibuprofen Photo (Catches Gastritis Contraindication)",
            "state": {
                "user_role": "patient",
                "patient_id": "PAT_1001",
                "user_message": "Can I take this tablet for my headache?",
                "image_path": "sample_brufen_400.jpg"
            }
        },
        {
            "title": "Scenario 3: Patient Uploads Amoxicillin Photo (Catches Severe Penicillin Allergy)",
            "state": {
                "user_role": "patient",
                "patient_id": "PAT_1001",
                "user_message": "Found this strip at home, what is it used for?",
                "image_path": "sample_novamox_500.jpg"
            }
        },
        {
            "title": "Scenario 4: Doctor Queries Patient Longitudinal History & Triage Logs",
            "state": {
                "user_role": "doctor",
                "patient_id": "PAT_1001",
                "user_message": "Show full history, allergies, and recent triage notes for PAT_1001.",
                "image_path": None
            }
        }
    ]

    for sc in test_scenarios:
        print("\n" + "=" * 80)
        print(sc["title"])
        print("=" * 80)
        result = app.invoke(sc["state"])
        print(result["final_response"])

if __name__ == "__main__":
    run_demo()
