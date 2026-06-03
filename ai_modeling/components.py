from dataclasses import dataclass, field
from typing import Optional, List
from enum import Enum


class ComponentType(Enum):
    ACTOR = "actor"
    ML_MODEL = "ml_model"
    PROCESS = "process"
    DATABASE = "database"
    DATA_STORE = "data_store"


@dataclass
class Component:
    """A node in an AI-enabled IS workflow."""
    id: str
    label: str
    component_type: ComponentType
    description: str = ""


@dataclass
class ConfidenceAnnotation:
    """
    Extension 1 — Prediction confidence threshold.
    Marks a prediction output with the minimum confidence required
    for automated action; predictions below trigger escalation.
    """
    threshold: float  # 0.0 – 1.0
    high_action: str = "proceed"
    low_action: str = "escalate"

    def __post_init__(self):
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"Threshold must be between 0 and 1, got {self.threshold}")


@dataclass
class DataQualityAnnotation:
    """
    Extension 4 — Data quality dependency.
    Annotates a training-data input with minimum quality requirements,
    making explicit the dependency that affects model reliability.
    """
    min_completeness: float = 0.9
    min_accuracy: float = 0.9
    dimensions: List[str] = field(default_factory=lambda: ["completeness", "accuracy"])

    def __post_init__(self):
        for val, name in [(self.min_completeness, "min_completeness"), (self.min_accuracy, "min_accuracy")]:
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {val}")


@dataclass
class RetrainingCycle:
    """
    Extension 3 — Model retraining feedback loop.
    Captures the cyclical dependency between a deployed ML model
    and its data environment through periodic retraining.
    """
    trigger: str          # e.g. "weekly", "on_drift", "on_feedback_threshold"
    feedback_source: str  # component id that supplies feedback data
    frequency: str = ""   # human-readable frequency description


@dataclass
class Flow:
    """A directed data flow between two components."""
    source_id: str
    target_id: str
    label: str = ""
    confidence: Optional[ConfidenceAnnotation] = None
    data_quality: Optional[DataQualityAnnotation] = None
    is_handoff: bool = False        # Extension 2: human-AI handoff decision point
    handoff_condition: str = ""     # Condition that triggers the handoff


@dataclass
class RetrainingLink:
    """Associates an ML model with its retraining cycle (Extension 3)."""
    model_id: str
    cycle: RetrainingCycle
