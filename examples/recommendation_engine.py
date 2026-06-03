"""
Example 1 — E-Commerce Recommendation Engine

Demonstrates all four notation extensions applied to a product
recommendation workflow (one of the reference systems from the paper).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ai_modeling import AISystemDiagram


def build() -> AISystemDiagram:
    diagram = AISystemDiagram(
        title="E-Commerce Recommendation Engine",
        description="AI-enabled product recommendations with confidence routing and weekly retraining",
    )

    # Components
    diagram.add_actor("user",       "Customer")
    diagram.add_process("feat",     "Feature Engineering")
    diagram.add_model("rec",        "Recommendation ML Model")
    diagram.add_actor("reviewer",   "Human Reviewer")
    diagram.add_database("prod_db", "Product Database")
    diagram.add_data_store("fb",    "Feedback Store")

    # Standard flows
    diagram.add_flow("user",    "feat",    "browse history")
    diagram.add_flow("prod_db", "feat",    "product catalog")
    diagram.add_flow("feat",    "rec",     "feature vector")
    diagram.add_flow("reviewer","user",    "curated suggestions")

    # Extension 1 — confidence annotation on recommendation output
    diagram.add_confidence_flow(
        "rec", "user",
        label="recommendations",
        threshold=0.80,
        high_action="display automatically",
        low_action="escalate to reviewer",
    )

    # Extension 2 — handoff when confidence falls below threshold
    diagram.add_handoff_flow(
        "rec", "reviewer",
        label="uncertain predictions",
        condition="confidence < 0.80",
    )

    # Extension 4 — data quality requirement on feedback
    diagram.add_quality_flow(
        "user", "fb",
        label="purchase feedback",
        min_completeness=0.85,
        min_accuracy=0.90,
    )

    # Extension 3 — weekly retraining cycle
    diagram.add_retraining_cycle(
        model_id="rec",
        feedback_source="fb",
        trigger="weekly",
        frequency="every 7 days",
    )

    return diagram


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    d = build()
    print(d.summary())
    d.render(output_path="outputs/recommendation_engine.png")
