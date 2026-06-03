from typing import Dict, Tuple, TYPE_CHECKING

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

if TYPE_CHECKING:
    from .diagram import AISystemDiagram

from .components import ComponentType

# ── Warm palette (matches portfolio) ────────────────────────────────────────
C = {
    ComponentType.ACTOR:      ("#EAE0CC", "#8A5A12"),
    ComponentType.ML_MODEL:   ("#C8882C", "#7A4E10"),
    ComponentType.PROCESS:    ("#E8DDD0", "#9A8A74"),
    ComponentType.DATABASE:   ("#D4C4B0", "#9A8A74"),
    ComponentType.DATA_STORE: ("#E0D4C0", "#9A8A74"),
}

CONFIDENCE_COLOR = "#C8882C"
HANDOFF_COLOR    = "#D64000"
RETRAIN_COLOR    = "#6B4226"
QUALITY_COLOR    = "#3A7D44"
BG_COLOR         = "#FAF7F2"
TEXT_COLOR       = "#1E1208"
MUTED_COLOR      = "#7A6450"


def _layout(diagram: "AISystemDiagram") -> Dict[str, Tuple[float, float]]:
    import networkx as nx
    G = nx.DiGraph()
    for cid in diagram.components:
        G.add_node(cid)
    for f in diagram.flows:
        G.add_edge(f.source_id, f.target_id)

    try:
        pos = nx.spring_layout(G, k=3.5, seed=7, iterations=80)
    except Exception:
        pos = {n: (i * 1.5, 0.0) for i, n in enumerate(G.nodes)}

    # Scale to [-3, 3] x [-2, 2]
    if len(pos) < 2:
        return {n: (0.0, 0.0) for n in pos}

    xs = [v[0] for v in pos.values()]
    ys = [v[1] for v in pos.values()]
    xr = max(xs) - min(xs) or 1.0
    yr = max(ys) - min(ys) or 1.0
    return {
        n: (((x - min(xs)) / xr) * 5.5 - 2.75,
            ((y - min(ys)) / yr) * 3.5 - 1.75)
        for n, (x, y) in pos.items()
    }


def _draw_component(ax, comp, x: float, y: float) -> None:
    W, H = 1.9, 0.72
    fc, ec = C[comp.component_type]
    text_color = "white" if comp.component_type == ComponentType.ML_MODEL else TEXT_COLOR

    style = "round,pad=0.08"
    lw    = 2.0 if comp.component_type == ComponentType.ML_MODEL else 1.5
    ls    = "--" if comp.component_type == ComponentType.DATABASE else "-"

    box = FancyBboxPatch(
        (x - W / 2, y - H / 2), W, H,
        boxstyle=style, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(box)

    if comp.component_type == ComponentType.ML_MODEL:
        ax.text(x, y + 0.08, comp.label, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=text_color, zorder=4)
        ax.text(x, y - 0.2, "⟨ML Model⟩", ha="center", va="center",
                fontsize=6.5, color=text_color, alpha=0.8, zorder=4)
    elif comp.component_type == ComponentType.DATABASE:
        ax.text(x, y + 0.08, comp.label, ha="center", va="center",
                fontsize=8.5, color=text_color, zorder=4)
        ax.text(x, y - 0.2, "⟨Database⟩", ha="center", va="center",
                fontsize=6.5, color=MUTED_COLOR, zorder=4)
    else:
        ax.text(x, y, comp.label, ha="center", va="center",
                fontsize=8.5, color=text_color, fontweight="bold", zorder=4)


def _arrow(ax, x1, y1, x2, y2, color, lw=1.6, ls="-", rad=0.1, zorder=2) -> None:
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        zorder=zorder,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )


def _midpoint(x1, y1, x2, y2, offset_x=0.0, offset_y=0.18):
    return (x1 + x2) / 2 + offset_x, (y1 + y2) / 2 + offset_y


def render_diagram(diagram: "AISystemDiagram", output_path: str = None, show: bool = True) -> None:
    """Render an AISystemDiagram to a matplotlib figure."""

    fig, ax = plt.subplots(figsize=(15, 9))
    ax.set_facecolor(BG_COLOR)
    fig.patch.set_facecolor(BG_COLOR)
    ax.set_xlim(-4.2, 4.2)
    ax.set_ylim(-3.1, 3.1)
    ax.axis("off")

    # Title
    ax.text(0, 2.82, diagram.title, ha="center", fontsize=14,
            fontweight="bold", color=TEXT_COLOR, fontfamily="serif")
    if diagram.description:
        ax.text(0, 2.55, diagram.description, ha="center", fontsize=8.5,
                color=MUTED_COLOR, style="italic")

    if not diagram.components:
        ax.text(0, 0, "No components added yet.", ha="center", fontsize=11, color=MUTED_COLOR)
        _finish(fig, ax, output_path, show)
        return

    pos = _layout(diagram)

    # ── Draw flows ───────────────────────────────────────────────────────────
    for flow in diagram.flows:
        if flow.source_id not in pos or flow.target_id not in pos:
            continue
        x1, y1 = pos[flow.source_id]
        x2, y2 = pos[flow.target_id]
        mx, my = _midpoint(x1, y1, x2, y2)

        if flow.is_handoff:
            # Extension 2 — dashed orange arrow + diamond marker
            _arrow(ax, x1, y1, x2, y2, color=HANDOFF_COLOR, lw=2.0, ls="--", rad=0.15)
            ax.plot(mx, my - 0.05, marker="D", ms=8, color=HANDOFF_COLOR, zorder=3)
            ax.text(mx, my + 0.22, f"⟨handoff⟩\n{flow.handoff_condition}",
                    ha="center", fontsize=6.8, color=HANDOFF_COLOR,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#FFF0E6", ec=HANDOFF_COLOR, alpha=0.92),
                    zorder=5)

        elif flow.confidence:
            # Extension 1 — amber solid arrow + threshold badge
            _arrow(ax, x1, y1, x2, y2, color=CONFIDENCE_COLOR, lw=2.0)
            label = f"{flow.label}\nconf ≥ {flow.confidence.threshold:.0%}"
            ax.text(mx, my + 0.22, label, ha="center", fontsize=7,
                    color=CONFIDENCE_COLOR, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8F0", ec=CONFIDENCE_COLOR, alpha=0.92),
                    zorder=5)

        elif flow.data_quality:
            # Extension 4 — green arrow + quality badge
            _arrow(ax, x1, y1, x2, y2, color=QUALITY_COLOR, lw=2.0)
            label = (
                f"{flow.label}\n"
                f"completeness ≥ {flow.data_quality.min_completeness:.0%} | "
                f"accuracy ≥ {flow.data_quality.min_accuracy:.0%}"
            )
            ax.text(mx, my + 0.22, label, ha="center", fontsize=6.5,
                    color=QUALITY_COLOR,
                    bbox=dict(boxstyle="round,pad=0.25", fc="#F0FFF4", ec=QUALITY_COLOR, alpha=0.92),
                    zorder=5)

        else:
            # Standard flow
            _arrow(ax, x1, y1, x2, y2, color="#777777")
            if flow.label:
                ax.text(mx, my + 0.16, flow.label, ha="center", fontsize=7, color=MUTED_COLOR, zorder=5)

    # ── Draw retraining cycles (Extension 3) ────────────────────────────────
    for link in diagram.retraining_links:
        if link.model_id not in pos or link.cycle.feedback_source not in pos:
            continue
        x1, y1 = pos[link.model_id]
        x2, y2 = pos[link.cycle.feedback_source]

        ax.annotate(
            "", xy=(x1, y1 - 0.38), xytext=(x2, y2 - 0.38),
            zorder=2,
            arrowprops=dict(
                arrowstyle="-|>", color=RETRAIN_COLOR, lw=2.0,
                linestyle=":", connectionstyle="arc3,rad=-0.45",
            ),
        )
        mx = (x1 + x2) / 2
        my = min(y1, y2) - 0.9
        ax.text(mx, my, f"⟨retrain: {link.cycle.trigger}⟩",
                ha="center", fontsize=7, color=RETRAIN_COLOR, style="italic",
                bbox=dict(boxstyle="round,pad=0.25", fc="#F5EFE6", ec=RETRAIN_COLOR, alpha=0.9),
                zorder=5)

    # ── Draw components on top ───────────────────────────────────────────────
    for cid, comp in diagram.components.items():
        if cid in pos:
            _draw_component(ax, comp, *pos[cid])

    # ── Legend ───────────────────────────────────────────────────────────────
    legend = [
        mpatches.Patch(fc=CONFIDENCE_COLOR, label="[1] Confidence annotation"),
        mpatches.Patch(fc=HANDOFF_COLOR,    label="[2] Human-AI handoff"),
        mpatches.Patch(fc=RETRAIN_COLOR,    label="[3] Retraining cycle"),
        mpatches.Patch(fc=QUALITY_COLOR,    label="[4] Data quality dep"),
    ]
    ax.legend(handles=legend, loc="lower right", fontsize=8,
              framealpha=0.92, edgecolor=MUTED_COLOR, facecolor=BG_COLOR)

    # ── Citation ─────────────────────────────────────────────────────────────
    ax.text(
        -4.1, -3.05,
        "Pohare & Lewis (2026). Bridging Modeling Gaps in System Analysis and Design for AI Systems in IS Education. MWAIS 2026.",
        fontsize=5.5, color="#AAAAAA", style="italic",
    )

    _finish(fig, ax, output_path, show)


def _finish(fig, ax, output_path, show):
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        print(f"Saved → {output_path}")
    if show:
        plt.show()
    plt.close()
