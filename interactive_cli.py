import os
import sys
from typing import Optional

from src.database.db_setup import init_db
from src.graph import build_healthcare_graph


def _prompt_role() -> str:
    while True:
        role = input("Select role [patient / doctor] (default: patient): ").strip().lower()
        if not role:
            return "patient"
        if role in ("patient", "doctor"):
            return role
        print("Invalid role. Please enter 'patient' or 'doctor'.")


def _prompt_patient_id() -> str:
    pid = input("Enter patient_id (default: PAT_1001): ").strip()
    return pid if pid else "PAT_1001"


def _normalize_image_path(raw_path: str) -> Optional[str]:
    cleaned = raw_path.strip().strip('"').strip("'")
    if not cleaned:
        return None
    expanded = os.path.expanduser(cleaned)
    if not os.path.exists(expanded):
        print(f"[Note] File not found at '{expanded}'. Vision node will use filename/message fallback.")
    return expanded


def main():
    print("=" * 72)
    print("  AgentH: Local-First Multi-Agent Healthcare Assistant (Interactive CLI)")
    print("=" * 72)
    print("Initializing SQLite EHR database and compiling LangGraph workflow...")
    init_db()
    app = build_healthcare_graph()
    print("Ready.\n")

    try:
        user_role = _prompt_role()
        patient_id = _prompt_patient_id()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        sys.exit(0)

    print(f"\nActive session -> Role: {user_role} | Patient ID: {patient_id}")
    print("Type 'exit' or 'quit' to end, or '/switch' to change role/patient_id.\n")

    while True:
        try:
            user_message = input(f"[{user_role}:{patient_id}] Message: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_message:
            continue
        if user_message.lower() in ("exit", "quit"):
            print("Session closed.")
            break
        if user_message.lower() == "/switch":
            user_role = _prompt_role()
            patient_id = _prompt_patient_id()
            print(f"\nSwitched session -> Role: {user_role} | Patient ID: {patient_id}\n")
            continue

        try:
            raw_img = input("Optional medicine/prescription image path (Enter to skip): ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        image_path = _normalize_image_path(raw_img)

        state = {
            "user_role": user_role,
            "patient_id": patient_id,
            "user_message": user_message,
            "image_path": image_path,
        }

        result = app.invoke(state)
        route = result.get("route", "unknown")
        warnings = result.get("safety_warnings", [])
        citations = result.get("citations", [])
        response = result.get("final_response", "")

        print("\n" + "-" * 72)
        print(f"Agent Route Selected : {route}")
        if warnings:
            print("Safety Alerts        :")
            for w in warnings:
                print(f"  [!] {w}")
        else:
            print("Safety Alerts        : None")

        if citations:
            print(f"Citations Used       : {', '.join(citations)}")
        else:
            print("Citations Used       : None")
        print("-" * 72)
        print(response)
        print("-" * 72 + "\n")


if __name__ == "__main__":
    main()
