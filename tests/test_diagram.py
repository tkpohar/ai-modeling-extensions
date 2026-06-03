import pytest
from ai_modeling import AISystemDiagram


@pytest.fixture
def base():
    return (
        AISystemDiagram("Test")
        .add_actor("user", "User")
        .add_model("model", "ML Model")
        .add_database("db", "Database")
    )


class TestComponentCreation:
    def test_add_multiple_types(self, base):
        assert len(base.components) == 3

    def test_component_ids_present(self, base):
        assert "user" in base.components
        assert "model" in base.components
        assert "db" in base.components

    def test_method_chaining(self):
        d = (AISystemDiagram("Chain")
             .add_actor("a", "Actor")
             .add_model("m", "Model")
             .add_data_store("s", "Store"))
        assert len(d.components) == 3


class TestFlows:
    def test_add_standard_flow(self, base):
        base.add_flow("user", "model", "input")
        assert len(base.flows) == 1
        assert base.flows[0].source_id == "user"

    def test_unknown_source_raises(self, base):
        with pytest.raises(ValueError, match="ghost"):
            base.add_flow("ghost", "model", "data")

    def test_unknown_target_raises(self, base):
        with pytest.raises(ValueError, match="ghost"):
            base.add_flow("user", "ghost", "data")

    def test_confidence_flow(self, base):
        base.add_confidence_flow("model", "user", "prediction", threshold=0.85)
        f = base.flows[0]
        assert f.confidence is not None
        assert f.confidence.threshold == 0.85

    def test_handoff_flow(self, base):
        base.add_actor("reviewer", "Reviewer")
        base.add_handoff_flow("model", "reviewer", "escalated", condition="conf < 0.8")
        f = base.flows[0]
        assert f.is_handoff
        assert "0.8" in f.handoff_condition

    def test_quality_flow(self, base):
        base.add_quality_flow("db", "model", "training data",
                               min_completeness=0.95, min_accuracy=0.98)
        f = base.flows[0]
        assert f.data_quality is not None
        assert f.data_quality.min_completeness == 0.95

    def test_multiple_flows(self, base):
        base.add_flow("user", "model", "A")
        base.add_flow("db", "model", "B")
        base.add_confidence_flow("model", "user", "C", threshold=0.9)
        assert len(base.flows) == 3


class TestRetrainingCycle:
    def test_add_retraining(self, base):
        base.add_data_store("fb", "Feedback")
        base.add_retraining_cycle("model", "fb", trigger="weekly")
        assert len(base.retraining_links) == 1

    def test_retraining_trigger(self, base):
        base.add_data_store("fb", "Feedback")
        base.add_retraining_cycle("model", "fb", trigger="on_drift")
        assert base.retraining_links[0].cycle.trigger == "on_drift"

    def test_invalid_model_raises(self, base):
        base.add_data_store("fb", "Feedback")
        with pytest.raises(ValueError):
            base.add_retraining_cycle("ghost", "fb", trigger="weekly")


class TestSummary:
    def test_summary_counts(self, base):
        base.add_actor("reviewer", "Reviewer")
        base.add_data_store("fb", "Feedback")
        base.add_confidence_flow("model", "user", "pred", threshold=0.8)
        base.add_handoff_flow("model", "reviewer", "esc", condition="conf < 0.8")
        base.add_retraining_cycle("model", "fb", trigger="weekly")

        s = base.summary()
        assert "Confidence annotations  : 1" in s
        assert "Human-AI handoff points : 1" in s
        assert "Retraining cycles       : 1" in s

    def test_summary_has_title(self, base):
        assert "Test" in base.summary()
