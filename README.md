# AI System Modeling Extensions

A Python toolkit for modeling AI-enabled information systems using extended IS notation — implementing the four notation extensions proposed in:

> **Pohare, T. & Lewis, W. (2026).** *Bridging Modeling Gaps in System Analysis and Design for AI Systems in Information Systems Education.* MWAIS 2026 Proceedings. [📄 Full Paper](https://aisel.aisnet.org/mwais2026/25)

---

## Background

Standard IS modeling tools (use case diagrams, DFDs, sequence diagrams) were designed for **deterministic software** — they assume consistent, predictable outputs given the same input. AI-enabled systems break this assumption: ML models produce probabilistic outputs, adapt through retraining, and depend on data quality in ways that conventional notation cannot represent.

This toolkit implements four targeted notation extensions that make these behaviors visible in IS diagrams.

---

## The Four Extensions

| # | Extension | What it captures |
|---|-----------|-----------------|
| **1** | Confidence annotation | Minimum confidence threshold on a prediction output; routes low-confidence outputs to human review |
| **2** | Human-AI handoff point | Explicit decision node marking where automated action hands off to a human reviewer |
| **3** | Retraining cycle | Cyclical feedback dependency between the deployed model and its data environment |
| **4** | Data quality dependency | Minimum completeness and accuracy requirements on training data inputs |

---

## Installation

```bash
git clone https://github.com/tkpohar/ai-modeling-extensions.git
cd ai-modeling-extensions
pip install -r requirements.txt
```

---

## Quick Start

```python
from ai_modeling import AISystemDiagram

diagram = (
    AISystemDiagram("Loan Approval System")
    .add_actor("applicant",   "Loan Applicant")
    .add_process("prep",      "Data Preprocessor")
    .add_model("risk_model",  "Credit Risk ML Model")
    .add_actor("underwriter", "Loan Underwriter")
    .add_database("credit_db","Credit Bureau DB")
    .add_data_store("history","Approval History")

    # Standard flows
    .add_flow("applicant", "prep",       "application data")
    .add_flow("credit_db", "prep",       "credit history")
    .add_flow("prep",      "risk_model", "feature vector")

    # Extension 1 — confidence threshold on risk score
    .add_confidence_flow(
        "risk_model", "applicant",
        label="loan decision",
        threshold=0.88,
        high_action="auto-approve",
        low_action="route to underwriter",
    )

    # Extension 2 — handoff for borderline cases
    .add_handoff_flow(
        "risk_model", "underwriter",
        label="borderline application",
        condition="confidence < 0.88",
    )

    # Extension 4 — data quality requirement on credit data
    .add_quality_flow(
        "credit_db", "prep",
        label="credit records",
        min_completeness=0.96,
        min_accuracy=0.98,
    )

    # Extension 3 — monthly retraining on approved/rejected outcomes
    .add_retraining_cycle(
        model_id="risk_model",
        feedback_source="history",
        trigger="monthly",
    )
)

print(diagram.summary())
diagram.render("outputs/loan_approval.png")
```

---

## Examples

Two reference workflows from the paper:

```bash
# E-commerce recommendation engine
python examples/recommendation_engine.py

# Medical decision support system
python examples/medical_decision_support.py
```

Generated diagrams are saved to `outputs/`.

---

## Running Tests

```bash
pytest tests/ -v
# With coverage
pytest tests/ -v --cov=ai_modeling --cov-report=term-missing
```

---

## Project Structure

```
ai-modeling-extensions/
├── ai_modeling/
│   ├── __init__.py       # Public API
│   ├── components.py     # Data classes for components and extensions
│   ├── diagram.py        # AISystemDiagram — main interface
│   └── renderer.py       # Matplotlib diagram renderer
├── examples/
│   ├── recommendation_engine.py
│   └── medical_decision_support.py
├── tests/
│   ├── test_components.py
│   └── test_diagram.py
├── outputs/              # Generated diagrams (git-ignored)
├── requirements.txt
└── setup.py
```

---

## Citation

```bibtex
@inproceedings{pohare2026bridging,
  title     = {Bridging Modeling Gaps in System Analysis and Design for AI Systems
               in Information Systems Education},
  author    = {Pohare, Tanvai and Lewis, Will},
  booktitle = {MWAIS 2026 Proceedings},
  year      = {2026},
  url       = {https://aisel.aisnet.org/mwais2026/25}
}
```

---

## License

MIT © 2026 Tanvai Pohare
