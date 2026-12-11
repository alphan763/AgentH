from langgraph.graph import StateGraph, END
from src.state import HealthcareState
from src.agents.nodes import (
    supervisor_node,
    emergency_node,
    symptom_intake_node,
    vision_rx_node,
    ehr_query_node,
    safety_verifier_node,
)

def route_decision(state: HealthcareState) -> str:
    return state["route"]

def build_healthcare_graph():
    workflow = StateGraph(HealthcareState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("emergency", emergency_node)
    workflow.add_node("symptom_intake", symptom_intake_node)
    workflow.add_node("vision_rx", vision_rx_node)
    workflow.add_node("ehr_query", ehr_query_node)
    workflow.add_node("safety_verifier", safety_verifier_node)

    workflow.set_entry_point("supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        route_decision,
        {
            "emergency": "emergency",
            "symptom_intake": "symptom_intake",
            "vision_rx": "vision_rx",
            "ehr_query": "ehr_query",
        },
    )

    workflow.add_edge("emergency", END)
    workflow.add_edge("symptom_intake", "safety_verifier")
    workflow.add_edge("vision_rx", "safety_verifier")
    workflow.add_edge("ehr_query", "safety_verifier")
    workflow.add_edge("safety_verifier", END)

    return workflow.compile()
