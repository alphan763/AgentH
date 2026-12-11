import json
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.agents.nodes import rag_engine
from src.database.db_setup import DB_PATH, get_patient_full_profile, init_db
from src.graph import build_healthcare_graph

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "web")
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    init_db()
    app.state.graph = build_healthcare_graph()
    yield


app = FastAPI(
    title="AgentH: Local-First Multi-Agent Healthcare Assistant",
    version="1.0.0",
    lifespan=lifespan,
)

if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
async def serve_index():
    index_path = os.path.join(WEB_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)


@app.get("/api/patients")
async def list_patients() -> List[Dict[str, Any]]:
    def _query():
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            "SELECT patient_id, full_name, age, sex, blood_group, chronic_conditions "
            "FROM patients ORDER BY patient_id ASC"
        )
        rows = []
        for row in cur.fetchall():
            item = dict(row)
            item["chronic_conditions"] = json.loads(item["chronic_conditions"] or "[]")
            rows.append(item)
        conn.close()
        return rows

    return await run_in_threadpool(_query)


@app.get("/api/patient/{patient_id}")
async def get_patient_detail(patient_id: str) -> Dict[str, Any]:
    def _load():
        profile = get_patient_full_profile(patient_id)
        if "error" in profile:
            return None
        notes = rag_engine.search_patient_notes(patient_id, "", top_k=10)
        profile["clinical_notes"] = notes
        return profile

    profile = await run_in_threadpool(_load)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")
    return profile


@app.post("/api/chat")
async def chat_endpoint(
    user_role: str = Form("patient"),
    patient_id: str = Form("PAT_1001"),
    user_message: str = Form(...),
    image: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    saved_image_path: Optional[str] = None
    if image is not None and image.filename:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        safe_name = os.path.basename(image.filename).replace(" ", "_")
        saved_image_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex[:8]}_{safe_name}")
        content = await image.read()
        if content:
            with open(saved_image_path, "wb") as f:
                f.write(content)
        else:
            saved_image_path = None

    state = {
        "user_role": user_role.strip().lower() or "patient",
        "patient_id": patient_id.strip() or "PAT_1001",
        "user_message": user_message.strip(),
        "image_path": saved_image_path,
    }

    t0 = time.perf_counter()
    try:
        result = await run_in_threadpool(app.state.graph.invoke, state)
    finally:
        if saved_image_path and os.path.exists(saved_image_path):
            try:
                os.remove(saved_image_path)
            except OSError:
                pass

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "route": result.get("route", "unknown"),
        "is_emergency": bool(result.get("is_emergency", False)),
        "extracted_medications": result.get("extracted_medications", []),
        "structured_symptoms": result.get("structured_symptoms", {}),
        "safety_warnings": result.get("safety_warnings", []),
        "citations": result.get("citations", []),
        "final_response": result.get("final_response", ""),
        "latency_ms": latency_ms,
    }
