import pytest
from ai_modeling.components import (
    ConfidenceAnnotation, DataQualityAnnotation, RetrainingCycle, Flow
)


class TestConfidenceAnnotation:
    def test_valid_threshold(self):
        ann = ConfidenceAnnotation(threshold=0.85)
        assert ann.threshold == 0.85

    def test_default_actions(self):
        ann = ConfidenceAnnotation(0.75)
        assert ann.high_action == "proceed"
        assert ann.low_action == "escalate"

    def test_custom_actions(self):
        ann = ConfidenceAnnotation(0.9, high_action="auto-approve", low_action="manual-review")
        assert ann.high_action == "auto-approve"
        assert ann.low_action == "manual-review"

    def test_boundary_zero(self):
        ann = ConfidenceAnnotation(0.0)
        assert ann.threshold == 0.0

    def test_boundary_one(self):
        ann = ConfidenceAnnotation(1.0)
        assert ann.threshold == 1.0

    def test_invalid_above_one(self):
        with pytest.raises(ValueError):
            ConfidenceAnnotation(1.5)

    def test_invalid_below_zero(self):
        with pytest.raises(ValueError):
            ConfidenceAnnotation(-0.1)


class TestDataQualityAnnotation:
    def test_defaults(self):
        dq = DataQualityAnnotation()
        assert dq.min_completeness == 0.9
        assert dq.min_accuracy == 0.9

    def test_custom_values(self):
        dq = DataQualityAnnotation(min_completeness=0.98, min_accuracy=0.99)
        assert dq.min_completeness == 0.98

    def test_dimensions_default(self):
        dq = DataQualityAnnotation()
        assert "completeness" in dq.dimensions
        assert "accuracy" in dq.dimensions

    def test_invalid_completeness(self):
        with pytest.raises(ValueError):
            DataQualityAnnotation(min_completeness=1.5)


class TestFlow:
    def test_standard_flow_has_no_extensions(self):
        f = Flow("a", "b", "data")
        assert not f.is_handoff
        assert f.confidence is None
        assert f.data_quality is None

    def test_flow_with_confidence(self):
        ann = ConfidenceAnnotation(0.8)
        f = Flow("model", "user", "prediction", confidence=ann)
        assert f.confidence.threshold == 0.8

    def test_handoff_flow(self):
        f = Flow("model", "reviewer", is_handoff=True, handoff_condition="conf < 0.8")
        assert f.is_handoff
        assert f.handoff_condition == "conf < 0.8"
