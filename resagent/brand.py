"""Brand tokens and helpers: derive chart palette + expose CSS vars."""

from __future__ import annotations

import colorsys


def _hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        max(0, min(255, round(r * 255))),
        max(0, min(255, round(g * 255))),
        max(0, min(255, round(b * 255))),
    )


def _shift_hue(hex_color: str, dh: float, ds: float = 0.0, dl: float = 0.0) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    h = (h + dh) % 1.0
    s = max(0.0, min(1.0, s + ds))
    l = max(0.0, min(1.0, l + dl))
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return _rgb_to_hex(r, g, b)


def default_palette(primary: str, accent: str, secondary: str) -> list[str]:
    """Generate an 8-color brand-coherent palette."""
    return [
        primary,
        accent,
        secondary,
        _shift_hue(primary, 0.08, dl=0.05),
        _shift_hue(accent, -0.05, dl=-0.05),
        _shift_hue(primary, 0.5, dl=0.1),
        _shift_hue(accent, 0.25, dl=0.05),
        _shift_hue(secondary, 0.1, dl=0.2),
    ]
