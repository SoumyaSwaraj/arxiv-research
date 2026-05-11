"""Chart specs → Chart.js / Plotly JSON, with brand palette applied."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from resagent.config import BrandConfig


ChartType = Literal["bar", "line", "scatter", "radar", "pie", "doughnut"]


@dataclass
class ChartSpec:
    type: ChartType
    title: str
    labels: list[str] = field(default_factory=list)
    datasets: list[dict] = field(default_factory=list)
    x_label: Optional[str] = None
    y_label: Optional[str] = None


@dataclass
class ChartBlock:
    spec: ChartSpec
    chartjs_config: dict
    plotly_config: dict


def make_chart(spec: ChartSpec, brand: Optional[BrandConfig] = None) -> ChartBlock:
    palette = (brand.palette() if brand else _DEFAULT_PALETTE)
    chartjs = _to_chartjs(spec, palette)
    plotly = _to_plotly(spec, palette)
    return ChartBlock(spec=spec, chartjs_config=chartjs, plotly_config=plotly)


_DEFAULT_PALETTE = [
    "#0B5FFF", "#22C55E", "#111827", "#F59E0B",
    "#EF4444", "#8B5CF6", "#06B6D4", "#64748B",
]


def _to_chartjs(spec: ChartSpec, palette: list[str]) -> dict:
    datasets: list[dict] = []
    for i, ds in enumerate(spec.datasets):
        color = palette[i % len(palette)]
        d = dict(ds)
        d.setdefault("backgroundColor", color if spec.type not in ("line", "scatter") else f"{color}33")
        d.setdefault("borderColor", color)
        d.setdefault("borderWidth", 2)
        datasets.append(d)

    return {
        "type": spec.type,
        "data": {"labels": spec.labels, "datasets": datasets},
        "options": {
            "responsive": True,
            "maintainAspectRatio": False,
            "plugins": {
                "title": {"display": bool(spec.title), "text": spec.title},
                "legend": {"position": "bottom"},
            },
            "scales": (
                {
                    "x": {"title": {"display": bool(spec.x_label), "text": spec.x_label or ""}},
                    "y": {"title": {"display": bool(spec.y_label), "text": spec.y_label or ""}},
                }
                if spec.type in ("bar", "line", "scatter")
                else {}
            ),
        },
    }


def _to_plotly(spec: ChartSpec, palette: list[str]) -> dict:
    traces: list[dict] = []
    for i, ds in enumerate(spec.datasets):
        color = palette[i % len(palette)]
        name = ds.get("label", f"series {i+1}")
        ys = ds.get("data", [])
        if spec.type == "bar":
            traces.append({"type": "bar", "x": spec.labels, "y": ys, "name": name, "marker": {"color": color}})
        elif spec.type == "line":
            traces.append({"type": "scatter", "mode": "lines+markers", "x": spec.labels, "y": ys, "name": name, "line": {"color": color}})
        elif spec.type == "scatter":
            traces.append({"type": "scatter", "mode": "markers", "x": spec.labels, "y": ys, "name": name, "marker": {"color": color}})
        elif spec.type in ("pie", "doughnut"):
            traces.append({"type": "pie", "labels": spec.labels, "values": ys, "name": name, "marker": {"colors": palette}})
        elif spec.type == "radar":
            traces.append({"type": "scatterpolar", "r": ys, "theta": spec.labels, "name": name, "fill": "toself"})
    return {
        "data": traces,
        "layout": {
            "title": spec.title,
            "xaxis": {"title": spec.x_label or ""},
            "yaxis": {"title": spec.y_label or ""},
            "colorway": palette,
        },
    }


def export_static_png(block: ChartBlock, out_path: str) -> str:
    """Render Plotly config to a static PNG (useful for the WeasyPrint PDF path)."""
    try:
        import plotly.io as pio  # type: ignore
    except ImportError as e:
        raise RuntimeError("plotly not installed. `pip install resagent[plot]`") from e
    fig = block.plotly_config
    pio.write_image(fig, out_path, format="png", width=1100, height=600)
    return out_path
