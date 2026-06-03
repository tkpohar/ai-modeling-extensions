"""
Example 2 — Medical Decision Support System

Higher-stakes domain requiring stricter confidence thresholds,
mandatory specialist handoff, and ethics-board-gated retraining.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ai_modeling import AISystemDiagram


def build() -> AISystemDiagram:
    diagram = AISystemDiagram(
        title="Medical Decision Support System",
        description="AI-assisted clinical diagnosis with mandatory human review and quarterly retraining",
    )

    # Components
    diagram.add_actor("clinician",      "Clinician")
    diagram.add_process("prep",         "Data Preprocessor")
    diagram.add_model("dx_model",       "Diagnosis ML Model")
    diagram.add_actor("specialist",     "Medical Specialist")
    diagram.add_database("ehr",         "EHR Database")
    diagram.add_data_store("outcomes",  "Clinical Outcomes")

    # Standard flows
    diagram.add_flow("clinician", "prep", "patient data")
    diagram.add_flow("prep",      "dx_model", "normalized features")

    # Extension 4 — strict quality requirement for medical records
    diagram.add_quality_flow(
        "ehr", "prep",
        label="historical records",
        min_completeness=0.98,
        min_accuracy=0.99,
    )

    # Extension 1 — high confidence threshold required in clinical context
    diagram.add_confidence_flow(
        "dx_model", "clinician",
        label="diagnosis suggestion",
        threshold=0.92,
        high_action="display as suggestion",
        low_action="require specialist review",
    )

    # Extension 2 — mandatory handoff for low confidence or critical conditions
    diagram.add_handoff_flow(
        "dx_model", "specialist",
        label="escalated case",
        condition="confidence < 0.92 or critical_flag = True",
    )

    # Extension 4 — quality requirements on outcome feedback
    diagram.add_quality_flow(
        "clinician", "outcomes",
        label="treatment outcomes",
        min_completeness=0.95,
        min_accuracy=0.97,
    )

    # Extension 3 — quarterly retraining with ethics board approval
    diagram.add_retraining_cycle(
        model_id="dx_model",
        feedback_source="outcomes",
        trigger="on_quarterly_review",
        frequency="quarterly with ethics board approval",
    )

    return diagram


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    d = build()
    print(d.summary())
    d.render(output_path="outputs/medical_decision_support.png")
