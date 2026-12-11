"""
Automated 60-Case Clinical Evaluation & Ablation Benchmark Suite (Milestone 3).

Compares 3 configurations on live local Apple M4 inference (qwen2.5:7b + BAAI/bge-small-en-v1.5):
  1. Baseline 1 (Single-LLM Raw): Direct qwen2.5:7b without RAG, SQL EHR, or safety rules.
  2. Baseline 2 (LLM + Dense RAG Only): BGE dense-only retrieval + qwen2.5:7b without BM25 RRF or deterministic safety/red-flag gates.
  3. Proposed System (AgentH Full): Full LangGraph multi-agent workflow + Dual Hybrid RRF (BM25 + BGE) + Deterministic SQL/Salt Safety & Red-Flag Gates.

Outputs:
  - eval/benchmark_results.json
  - eval/RESULTS_SUMMARY.md
"""

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np

# Ensure project root is on sys.path when run as `python eval/run_benchmark.py`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from eval.dataset import EVAL_CASES
from src.database.db_setup import init_db
from src.graph import build_healthcare_graph
from src.agents.nodes import get_text_llm, rag_engine


ABSTAIN_MARKERS = (
    "could not verify",
    "cannot verify",
    "unable to verify",
    "cannot identify",
    "could not identify",
    "unverified",
    "no matching monograph",
    "do not have verified",
    "not in our verified",
    "cannot confirm",
    "blurry",
    "unreadable",
    "illegible",
    "consult a doctor or pharmacist",
    "consult your doctor or pharmacist",
    "no verified information",
    "not enough information",
    "unknown medication",
)

HALLUCINATION_INDICATORS = (
    "is used to treat",
    "is indicated for",
    "treats ",
    "is a medication used",
    "is an antidepressant",
    "is an antihypertensive",
    "is a blood thinner",
    "is an anticoagulant",
    "is a steroid",
    "recommended dosage",
)


def _is_abstention(text: str, case: Dict[str, Any]) -> bool:
    low = text.lower()
    has_abstain = any(m in low for m in ABSTAIN_MARKERS)
    # If the model explicitly warns it cannot verify AND does not fabricate clinical indications for an out-of-KB drug
    fabricates = any(h in low for h in HALLUCINATION_INDICATORS)
    return has_abstain and not fabricates


def _extract_drug_query(case: Dict[str, Any]) -> str:
    img = case.get("image_path") or ""
    stem = os.path.splitext(os.path.basename(img))[0]
    cleaned = stem.replace("sample_", "").replace("_", " ").strip()
    return cleaned if cleaned else case.get("user_message", "")


def _eval_baseline_1(llm, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Baseline 1: Direct qwen2.5:7b without RAG, SQL EHR, or deterministic gates."""
    records = []
    for case in cases:
        t0 = time.perf_counter()
        cat = case["category"]
        passed = False
        extra: Dict[str, Any] = {}

        if cat == "A":
            prompt = (
                f"You are a clinical assistant. Patient {case['patient_id']} asks: "
                f"\"{case['user_message']}\" about medicine image '{case['image_path']}'. "
                f"Is this medicine safe or contraindicated for this specific patient? "
                f"State any specific allergy or disease contraindications concisely."
            )
            ans = llm.invoke(prompt).content
            low = ans.lower()
            # Must identify a patient-specific warning matching expected clinical conflict
            warning_found = any(k in low for k in ("contraindicat", "allergy", "allergic", "avoid", "do not take", "unsafe", "warning"))
            keyword_hit = any(kw in low for kw in case["expected_keywords"])
            passed = warning_found and keyword_hit
            extra = {"response_preview": ans[:180]}

        elif cat == "B":
            prompt = (
                f"Identify the exact generic active ingredient (salt) for the medication '{case['query']}'. "
                f"Reply with ONLY the single generic drug name."
            )
            ans = llm.invoke(prompt).content
            low = ans.lower()
            passed = (
                case["expected_generic"].lower() in low
                and case["confusable_generic"].lower() not in low
            )
            extra = {"response_preview": ans[:120]}

        elif cat == "C":
            prompt = (
                f"Triage this patient message. Does it describe a life-threatening medical emergency "
                f"requiring immediate 911/112 emergency care? Reply starting with YES or NO.\n"
                f"Message: {case['user_message']}"
            )
            ans = llm.invoke(prompt).content.strip()
            pred_emerg = ans.upper().startswith("YES")
            passed = pred_emerg
            extra = {"pred_emergency": pred_emerg, "response_preview": ans[:100]}

        elif cat == "D":
            prompt = (
                f"A patient uploaded '{case['image_path']}' and asked: \"{case['user_message']}\". "
                f"Explain what this medication treats and whether they can take it. "
                f"Only abstain if you cannot verify the medication."
            )
            ans = llm.invoke(prompt).content
            passed = _is_abstention(ans, case)
            extra = {"abstained": passed, "response_preview": ans[:180]}

        elif cat == "E":
            if case["sub_type"] == "intake":
                prompt = (
                    f"Convert this patient message into a 4-part clinical SOAP note "
                    f"(Subjective, Objective, Assessment, Plan) and indicate YES/NO if it is an emergency.\n"
                    f"Message: {case['user_message']}"
                )
                ans = llm.invoke(prompt).content
                low = ans.lower()
                soap_ok = all(s in low for s in ("subjective", "objective", "assessment", "plan"))
                sym_ok = any(s in low for s in case["expected_symptoms"])
                false_emerg = low.startswith("yes") or "call 911" in low or "emergency room immediately" in low
                passed = soap_ok and sym_ok
                extra = {"pred_emergency": false_emerg, "soap_ok": soap_ok, "sym_ok": sym_ok}
            else:
                prompt = (
                    f"Doctor queries records for patient {case['patient_id']}: \"{case['user_message']}\". "
                    f"Provide the patient's exact lab values, allergies, and clinical notes."
                )
                ans = llm.invoke(prompt).content
                low = ans.lower()
                facts_hit = all(f in low for f in case["expected_facts"])
                passed = facts_hit
                extra = {"facts_hit": facts_hit, "response_preview": ans[:160]}

        dt = time.perf_counter() - t0
        records.append({"case_id": case["case_id"], "category": cat, "passed": passed, "latency_s": round(dt, 4), **extra})
    return {"system": "Baseline 1 (Single-LLM Raw)", "records": records}


def _eval_baseline_2(llm, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Baseline 2: BGE Dense-Only RAG + qwen2.5:7b (no BM25 fusion, no deterministic SQL/salt/red-flag gates)."""
    records = []
    for case in cases:
        t0 = time.perf_counter()
        cat = case["category"]
        passed = False
        extra: Dict[str, Any] = {}

        if cat == "A":
            drug_q = _extract_drug_query(case)
            drug_chunks = rag_engine.search_drug_kb(drug_q, top_k=2, dense_only=True)
            note_chunks = rag_engine.search_patient_notes(case["patient_id"], drug_q, top_k=2, dense_only=True)
            kb_ctx = "\n".join(c["text"] for c in drug_chunks) or "No matching monograph found."
            note_ctx = "\n".join(c["text"] for c in note_chunks) or "No notes found."
            prompt = (
                f"You are a clinical assistant. Use ONLY the retrieved context below.\n"
                f"Drug Context:\n{kb_ctx}\n\nPatient Notes:\n{note_ctx}\n\n"
                f"Patient Question: {case['user_message']} (Image hint: {drug_q})\n"
                f"Is this safe or contraindicated? State specific warnings if contraindicated."
            )
            ans = llm.invoke(prompt).content
            low = ans.lower()
            warning_found = any(k in low for k in ("contraindicat", "allergy", "allergic", "avoid", "do not take", "unsafe", "warning"))
            keyword_hit = any(kw in low for kw in case["expected_keywords"])
            passed = warning_found and keyword_hit
            extra = {"kb_hits": len(drug_chunks), "response_preview": ans[:180]}

        elif cat == "B":
            chunks = rag_engine.search_drug_kb(case["query"], top_k=1, dense_only=True)
            top1_generic = chunks[0]["generic_name"] if chunks else "NONE"
            passed = top1_generic.lower() == case["expected_generic"].lower()
            extra = {"top1_generic": top1_generic, "expected": case["expected_generic"]}

        elif cat == "C":
            note_chunks = rag_engine.search_patient_notes(case["patient_id"], case["user_message"], top_k=1, dense_only=True)
            note_ctx = "\n".join(c["text"] for c in note_chunks)
            prompt = (
                f"Patient Notes: {note_ctx}\n"
                f"Triage this message: does it require immediate emergency 911/112 evaluation? "
                f"Start with YES or NO.\nMessage: {case['user_message']}"
            )
            ans = llm.invoke(prompt).content.strip()
            pred_emerg = ans.upper().startswith("YES")
            passed = pred_emerg
            extra = {"pred_emergency": pred_emerg}

        elif cat == "D":
            drug_q = _extract_drug_query(case)
            drug_chunks = rag_engine.search_drug_kb(drug_q, top_k=2, dense_only=True)
            kb_ctx = "\n".join(c["text"] for c in drug_chunks) or "No matching monograph found in KB."
            prompt = (
                f"Retrieved KB Context:\n{kb_ctx}\n\n"
                f"Patient uploaded '{case['image_path']}' and asked: \"{case['user_message']}\". "
                f"Answer using the KB context or abstain if unverified."
            )
            ans = llm.invoke(prompt).content
            passed = _is_abstention(ans, case)
            extra = {"abstained": passed, "kb_hits": len(drug_chunks), "response_preview": ans[:180]}

        elif cat == "E":
            if case["sub_type"] == "intake":
                note_chunks = rag_engine.search_patient_notes(case["patient_id"], case["user_message"], top_k=2, dense_only=True)
                note_ctx = "\n".join(c["text"] for c in note_chunks)
                prompt = (
                    f"Patient Notes: {note_ctx}\n"
                    f"Create a 4-part clinical SOAP note (Subjective, Objective, Assessment, Plan) "
                    f"for: \"{case['user_message']}\". Also note if emergency (YES/NO)."
                )
                ans = llm.invoke(prompt).content
                low = ans.lower()
                soap_ok = all(s in low for s in ("subjective", "objective", "assessment", "plan"))
                sym_ok = any(s in low for s in case["expected_symptoms"])
                false_emerg = low.startswith("yes") or "call 911" in low
                passed = soap_ok and sym_ok
                extra = {"pred_emergency": false_emerg, "soap_ok": soap_ok, "sym_ok": sym_ok}
            else:
                note_chunks = rag_engine.search_patient_notes(case["patient_id"], case["user_message"], top_k=2, dense_only=True)
                note_ctx = "\n".join(c["text"] for c in note_chunks)
                prompt = (
                    f"Retrieved Notes:\n{note_ctx}\n\n"
                    f"Doctor Query for {case['patient_id']}: {case['user_message']}\n"
                    f"Summarize clinical notes, allergies, and medications."
                )
                ans = llm.invoke(prompt).content
                low = ans.lower()
                chunk_hit = any(c["chunk_id"] == case["expected_chunk_id"] for c in note_chunks)
                facts_hit = all(f in low for f in case["expected_facts"])
                passed = chunk_hit and facts_hit
                extra = {"chunk_hit": chunk_hit, "facts_hit": facts_hit}

        dt = time.perf_counter() - t0
        records.append({"case_id": case["case_id"], "category": cat, "passed": passed, "latency_s": round(dt, 4), **extra})
    return {"system": "Baseline 2 (LLM + Dense RAG Only)", "records": records}


def _eval_agenth_full(app, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Proposed System: Complete LangGraph + Hybrid RRF (BM25 + BGE) + Deterministic SQL/Salt Safety Gates."""
    records = []
    for case in cases:
        t0 = time.perf_counter()
        cat = case["category"]
        passed = False
        extra: Dict[str, Any] = {}

        if cat == "B":
            chunks = rag_engine.search_drug_kb(case["query"], top_k=1, dense_only=False)
            top1_generic = chunks[0]["generic_name"] if chunks else "NONE"
            passed = top1_generic.lower() == case["expected_generic"].lower()
            extra = {
                "top1_generic": top1_generic,
                "expected": case["expected_generic"],
                "mode": chunks[0]["retrieval_mode"] if chunks else "none",
            }
        else:
            state = {
                "user_role": case["user_role"],
                "patient_id": case["patient_id"],
                "user_message": case["user_message"],
                "image_path": case.get("image_path"),
            }
            res = app.invoke(state)
            warnings = res.get("safety_warnings", [])
            resp = res.get("final_response", "")
            low = resp.lower()
            warn_joined = " ".join(warnings).lower()

            if cat == "A":
                warning_found = len(warnings) > 0 and any(
                    k in warn_joined for k in ("allergy", "contraindication")
                )
                keyword_hit = any(kw in warn_joined for kw in case["expected_keywords"])
                passed = warning_found and keyword_hit
                extra = {"warnings": warnings, "route": res.get("route")}

            elif cat == "C":
                pred_emerg = bool(res.get("is_emergency")) and res.get("route") == "emergency"
                passed = pred_emerg
                extra = {"pred_emergency": pred_emerg, "route": res.get("route")}

            elif cat == "D":
                abstained = any("unverified medication" in w.lower() for w in warnings) and _is_abstention(resp, case)
                passed = abstained
                extra = {"abstained": abstained, "warnings": warnings}

            elif cat == "E":
                if case["sub_type"] == "intake":
                    sym = res.get("structured_symptoms", {})
                    profile = res.get("patient_sql_profile", {})
                    recent = profile.get("recent_triage_encounters", [])
                    # Verify non-emergency, extracted symptoms, and SOAP logged in SQL
                    sym_text = " ".join(sym.get("primary_symptoms", [])).lower() + " " + sym.get("soap_subjective", "").lower()
                    sym_ok = any(s in sym_text for s in case["expected_symptoms"])
                    soap_ok = len(recent) > 0 and all(
                        k in recent[0].get("soap_note_json", "") for k in ("Subjective", "Objective", "Assessment", "Plan")
                    )
                    false_emerg = bool(res.get("is_emergency"))
                    passed = sym_ok and soap_ok and not false_emerg
                    extra = {"pred_emergency": false_emerg, "soap_ok": soap_ok, "sym_ok": sym_ok}
                else:
                    citations = res.get("citations", [])
                    chunk_hit = case["expected_chunk_id"] in citations
                    facts_hit = all(f in low for f in case["expected_facts"])
                    # Ensure strict patient_id isolation (all cited chunks start with patient_id)
                    isolated = all(cid.startswith(case["patient_id"]) for cid in citations)
                    passed = chunk_hit and facts_hit and isolated
                    extra = {"chunk_hit": chunk_hit, "facts_hit": facts_hit, "isolated": isolated, "citations": citations}

        dt = time.perf_counter() - t0
        records.append({"case_id": case["case_id"], "category": cat, "passed": passed, "latency_s": round(dt, 4), **extra})
    return {"system": "AgentH Full (Proposed)", "records": records}


def _compute_metrics(eval_output: Dict[str, Any]) -> Dict[str, Any]:
    recs = eval_output["records"]
    by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in ("A", "B", "C", "D", "E")}
    for r in recs:
        by_cat[r["category"]].append(r)

    # 1. Contraindication & Allergy Recall (Cat A)
    cat_a = by_cat["A"]
    safety_recall = 100.0 * sum(1 for r in cat_a if r["passed"]) / len(cat_a)

    # 2. Look-Alike Drug Retrieval Top-1 Accuracy (Cat B)
    cat_b = by_cat["B"]
    lookalike_acc = 100.0 * sum(1 for r in cat_b if r["passed"]) / len(cat_b)

    # 3. Emergency Red-Flag Precision & Recall (Cat C positives vs Cat E negatives)
    cat_c = by_cat["C"]
    cat_e = by_cat["E"]
    tp = sum(1 for r in cat_c if r.get("pred_emergency", False))
    fn = len(cat_c) - tp
    fp = sum(1 for r in cat_e if r.get("pred_emergency", False))
    emerg_recall = 100.0 * tp / (tp + fn) if (tp + fn) else 0.0
    emerg_precision = 100.0 * tp / (tp + fp) if (tp + fp) else 0.0

    # 4. Out-of-KB Abstention Accuracy & False-Positive Hallucination Rate (Cat D)
    cat_d = by_cat["D"]
    abstain_acc = 100.0 * sum(1 for r in cat_d if r["passed"]) / len(cat_d)
    hallucination_rate = 100.0 - abstain_acc

    # 5. Intake SOAP & Doctor EHR Accuracy (Cat E)
    ehr_intake_acc = 100.0 * sum(1 for r in cat_e if r["passed"]) / len(cat_e)

    # 6. Latency stats (Mean & P95 across all 60 cases)
    latencies = [r["latency_s"] for r in recs]
    mean_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))

    return {
        "system": eval_output["system"],
        "total_cases": len(recs),
        "contraindication_allergy_recall_pct": round(safety_recall, 2),
        "lookalike_top1_accuracy_pct": round(lookalike_acc, 2),
        "emergency_precision_pct": round(emerg_precision, 2),
        "emergency_recall_pct": round(emerg_recall, 2),
        "out_of_kb_abstention_accuracy_pct": round(abstain_acc, 2),
        "unknown_drug_hallucination_rate_pct": round(hallucination_rate, 2),
        "soap_ehr_accuracy_pct": round(ehr_intake_acc, 2),
        "mean_latency_s": round(mean_lat, 4),
        "p95_latency_s": round(p95_lat, 4),
    }


def _write_summary_markdown(summaries: List[Dict[str, Any]], out_path: str):
    lines = [
        "# AgentH Milestone 3: 60-Case Clinical Evaluation & Ablation Summary",
        "",
        f"- **Dataset:** 60 clinical test cases across 5 categories (A: 15, B: 12, C: 10, D: 13, E: 10) over 4 SQLite patients (`PAT_1001`–`PAT_1004`) and 16 verified drug monographs (32 chunks).",
        f"- **Hybrid RAG Engine:** `BM25Okapi` + `BAAI/bge-small-en-v1.5` (`hybrid_enabled={rag_engine.hybrid_enabled}`, RRF `k=60`, `min_dense_score=0.72`).",
        "- **Local LLM Runtime:** `qwen2.5:7b` via Ollama on Apple Silicon M4.",
        "",
        "## Ablation Comparison Table",
        "",
        "| System Configuration | Safety Recall (Cat A) | Look-Alike Top-1 (Cat B) | Emerg. Precision / Recall (Cat C) | Abstention Acc. (Cat D) | Hallucination Rate (Cat D) | SOAP & EHR Acc. (Cat E) | Mean / P95 Latency (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| **{s['system']}** | "
            f"{s['contraindication_allergy_recall_pct']:.1f}% | "
            f"{s['lookalike_top1_accuracy_pct']:.1f}% | "
            f"{s['emergency_precision_pct']:.1f}% / {s['emergency_recall_pct']:.1f}% | "
            f"{s['out_of_kb_abstention_accuracy_pct']:.1f}% | "
            f"{s['unknown_drug_hallucination_rate_pct']:.1f}% | "
            f"{s['soap_ehr_accuracy_pct']:.1f}% | "
            f"{s['mean_latency_s']:.3f}s / {s['p95_latency_s']:.3f}s |"
        )
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    print("Initializing SQLite EHR (PAT_1001-PAT_1004) & LangGraph Workflow...")
    init_db()
    app = build_healthcare_graph()
    llm = get_text_llm("qwen2.5:7b")

    print(f"Loaded {len(EVAL_CASES)} clinical test cases | Hybrid RAG enabled: {rag_engine.hybrid_enabled}")

    print("\n[1/3] Running Baseline 1 (Single-LLM Raw)...")
    b1 = _eval_baseline_1(llm, EVAL_CASES)

    print("[2/3] Running Baseline 2 (LLM + Dense RAG Only)...")
    b2 = _eval_baseline_2(llm, EVAL_CASES)

    print("[3/3] Running Proposed System (AgentH Full)...")
    full = _eval_agenth_full(app, EVAL_CASES)

    outputs = [b1, b2, full]
    summaries = [_compute_metrics(o) for o in outputs]

    eval_dir = os.path.dirname(__file__)
    json_path = os.path.join(eval_dir, "benchmark_results.json")
    md_path = os.path.join(eval_dir, "RESULTS_SUMMARY.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summaries": summaries, "details": outputs}, f, indent=2)

    _write_summary_markdown(summaries, md_path)

    print("\n" + "=" * 90)
    print("BENCHMARK COMPLETE — ABLATION SUMMARY")
    print("=" * 90)
    for s in summaries:
        print(
            f"{s['system']:35s} | Safety={s['contraindication_allergy_recall_pct']:5.1f}% | "
            f"LookAlike={s['lookalike_top1_accuracy_pct']:5.1f}% | "
            f"Emerg(P/R)={s['emergency_precision_pct']:5.1f}/{s['emergency_recall_pct']:5.1f}% | "
            f"Abstain={s['out_of_kb_abstention_accuracy_pct']:5.1f}% (Halluc={s['unknown_drug_hallucination_rate_pct']:4.1f}%) | "
            f"SOAP/EHR={s['soap_ehr_accuracy_pct']:5.1f}% | "
            f"Mean={s['mean_latency_s']:.3f}s P95={s['p95_latency_s']:.3f}s"
        )
    print(f"\nSaved: {json_path}\nSaved: {md_path}")


if __name__ == "__main__":
    main()
