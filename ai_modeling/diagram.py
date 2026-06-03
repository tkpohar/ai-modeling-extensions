from typing import Dict, List
from .components import (
    Component, ComponentType,
    Flow, RetrainingLink,
    ConfidenceAnnotation, DataQualityAnnotation, RetrainingCycle,
)


class AISystemDiagram:
    """
    Models an AI-enabled information system workflow using extended IS notation.

    Implements four notation extensions proposed in:
        Pohare, T. & Lewis, W. (2026). Bridging Modeling Gaps in System Analysis
        and Design for AI Systems in Information Systems Education. MWAIS 2026.

    Extensions:
        [1] Confidence annotations  — threshold on prediction outputs
        [2] Human-AI handoff points — explicit escalation decision nodes
        [3] Retraining cycles       — feedback loop from system to model
        [4] Data quality deps       — quality requirements on training data

    Example::

        diagram = (
            AISystemDiagram("Recommendation Engine")
            .add_actor("user", "Customer")
            .add_model("rec", "Recommender ML Model")
            .add_database("db", "Product DB")
            .add_actor("reviewer", "Human Reviewer")
            .add_flow("user", "rec", "browse history")
            .add_confidence_flow("rec", "user", "recommendations", threshold=0.80)
            .add_handoff_flow("rec", "reviewer", "uncertain predictions",
                              condition="confidence < 0.80")
        )
        diagram.render("rec_engine.png")
    """

    def __init__(self, title: str, description: str = ""):
        self.title = title
        self.description = description
        self.components: Dict[str, Component] = {}
        self.flows: List[Flow] = []
        self.retraining_links: List[RetrainingLink] = []

    # ── Component builders ──────────────────────────────────────────────────

    def add_actor(self, id: str, label: str, description: str = "") -> "AISystemDiagram":
        """Add a human actor (user, reviewer, administrator)."""
        return self._add(id, label, ComponentType.ACTOR, description)

    def add_model(self, id: str, label: str, description: str = "") -> "AISystemDiagram":
        """Add an ML model component."""
        return self._add(id, label, ComponentType.ML_MODEL, description)

    def add_process(self, id: str, label: str, description: str = "") -> "AISystemDiagram":
        """Add a processing step."""
        return self._add(id, label, ComponentType.PROCESS, description)

    def add_database(self, id: str, label: str, description: str = "") -> "AISystemDiagram":
        """Add a database."""
        return self._add(id, label, ComponentType.DATABASE, description)

    def add_data_store(self, id: str, label: str, description: str = "") -> "AISystemDiagram":
        """Add a data store (flat file, log, cache)."""
        return self._add(id, label, ComponentType.DATA_STORE, description)

    # ── Flow builders ───────────────────────────────────────────────────────

    def add_flow(self, source: str, target: str, label: str = "") -> "AISystemDiagram":
        """Add a standard data flow."""
        self._check(source, target)
        self.flows.append(Flow(source, target, label))
        return self

    def add_confidence_flow(
        self,
        source: str,
        target: str,
        label: str,
        threshold: float,
        high_action: str = "proceed",
        low_action: str = "escalate",
    ) -> "AISystemDiagram":
        """
        Extension 1 — Add a prediction flow with a confidence threshold annotation.

        Args:
            source: ID of the ML model component.
            target: ID of the receiving component.
            label: Flow label (e.g. "product recommendations").
            threshold: Minimum confidence for automated action (0.0–1.0).
            high_action: Action when confidence >= threshold.
            low_action:  Action when confidence < threshold.
        """
        self._check(source, target)
        ann = ConfidenceAnnotation(threshold, high_action, low_action)
        self.flows.append(Flow(source, target, label, confidence=ann))
        return self

    def add_handoff_flow(
        self,
        source: str,
        target: str,
        label: str,
        condition: str,
    ) -> "AISystemDiagram":
        """
        Extension 2 — Add a human-AI handoff decision point.

        Args:
            source:    ID of the ML model component.
            target:    ID of the human reviewer/actor.
            label:     Flow label.
            condition: Boolean condition that triggers the handoff
                       (e.g. "confidence < 0.80").
        """
        self._check(source, target)
        self.flows.append(Flow(source, target, label, is_handoff=True, handoff_condition=condition))
        return self

    def add_quality_flow(
        self,
        source: str,
        target: str,
        label: str,
        min_completeness: float = 0.9,
        min_accuracy: float = 0.9,
    ) -> "AISystemDiagram":
        """
        Extension 4 — Add a data flow with quality requirements.

        Args:
            source:           ID of the data source component.
            target:           ID of the ML model or process.
            label:            Flow label.
            min_completeness: Minimum required data completeness (0.0–1.0).
            min_accuracy:     Minimum required data accuracy (0.0–1.0).
        """
        self._check(source, target)
        ann = DataQualityAnnotation(min_completeness, min_accuracy)
        self.flows.append(Flow(source, target, label, data_quality=ann))
        return self

    def add_retraining_cycle(
        self,
        model_id: str,
        feedback_source: str,
        trigger: str,
        frequency: str = "",
    ) -> "AISystemDiagram":
        """
        Extension 3 — Add a model retraining feedback cycle.

        Args:
            model_id:        ID of the ML model that gets retrained.
            feedback_source: ID of the component supplying feedback data.
            trigger:         What triggers retraining (e.g. "weekly", "on_drift").
            frequency:       Human-readable frequency description.
        """
        self._check(model_id, feedback_source)
        cycle = RetrainingCycle(trigger, feedback_source, frequency)
        self.retraining_links.append(RetrainingLink(model_id, cycle))
        return self

    # ── Output ──────────────────────────────────────────────────────────────

    def render(self, output_path: str = None, show: bool = True) -> None:
        """Render the diagram to a matplotlib figure."""
        from .renderer import render_diagram
        render_diagram(self, output_path=output_path, show=show)

    def summary(self) -> str:
        """Return a plain-text summary of the diagram and its active extensions."""
        conf    = [f for f in self.flows if f.confidence]
        handoff = [f for f in self.flows if f.is_handoff]
        quality = [f for f in self.flows if f.data_quality]

        lines = [
            f"{'─' * 50}",
            f"  {self.title}",
            f"{'─' * 50}",
            f"  Components : {len(self.components)}",
            f"  Flows      : {len(self.flows)}",
            "",
            "  Active extensions:",
            f"    [1] Confidence annotations  : {len(conf)} flow(s)",
            f"    [2] Human-AI handoff points : {len(handoff)} flow(s)",
            f"    [3] Retraining cycles       : {len(self.retraining_links)}",
            f"    [4] Data quality deps       : {len(quality)} flow(s)",
            f"{'─' * 50}",
        ]

        if conf:
            lines.append("\n  Confidence flows:")
            for f in conf:
                lines.append(f"    {f.source_id} → {f.target_id}  [threshold={f.confidence.threshold:.0%}]")

        if handoff:
            lines.append("\n  Handoff flows:")
            for f in handoff:
                lines.append(f"    {f.source_id} → {f.target_id}  [if {f.handoff_condition}]")

        if self.retraining_links:
            lines.append("\n  Retraining cycles:")
            for r in self.retraining_links:
                lines.append(f"    {r.model_id} ← {r.cycle.feedback_source}  [trigger: {r.cycle.trigger}]")

        if quality:
            lines.append("\n  Data quality flows:")
            for f in quality:
                lines.append(
                    f"    {f.source_id} → {f.target_id}"
                    f"  [completeness≥{f.data_quality.min_completeness:.0%},"
                    f" accuracy≥{f.data_quality.min_accuracy:.0%}]"
                )

        return "\n".join(lines)

    # ── Internals ───────────────────────────────────────────────────────────

    def _add(self, id: str, label: str, ctype: ComponentType, desc: str) -> "AISystemDiagram":
        self.components[id] = Component(id, label, ctype, desc)
        return self

    def _check(self, *ids: str) -> None:
        for id in ids:
            if id not in self.components:
                raise ValueError(
                    f"Component '{id}' not found. "
                    f"Add it before creating flows. "
                    f"Known components: {list(self.components.keys())}"
                )
