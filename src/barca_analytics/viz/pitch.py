"""One consistent matplotlib/mplsoccer style for every figure in the project.

Colour roles (validated reference palette): categorical slot order is fixed and follows the entity, never rank.
  slot 1 blue   -> Barcelona / our model
  slot 2 orange -> opponent / benchmark
  slot 3 aqua   -> third series
Sequential = one blue ramp light->dark. Diverging = blue <-> red with a neutral grey midpoint.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BARCA, OPP, THIRD = SERIES[0], SERIES[1], SERIES[2]
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#1757ac", "#84b9f3", "#efefef", "#f29a9a", "#c42f30"])


def set_style():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "lines.linewidth": 2.0, "lines.markersize": 7,
        "legend.frameon": False, "legend.labelcolor": INK_2, "figure.dpi": 110, "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })


def half_pitch(ax=None, figsize=(7, 5.2)):
    """Vertical attacking half in StatsBomb coordinates."""
    from mplsoccer import VerticalPitch

    p = VerticalPitch(pitch_type="statsbomb", half=True, pitch_color=SURFACE, line_color=AXIS, linewidth=1,
                      goal_type="box", pad_bottom=-8)
    if ax is None:
        fig, ax = p.draw(figsize=figsize)
    else:
        p.draw(ax=ax)
    return p, ax


def full_pitch(ax=None, figsize=(9, 6), pitch_type="statsbomb", **kw):
    from mplsoccer import Pitch

    p = Pitch(pitch_type=pitch_type, pitch_color=SURFACE, line_color=AXIS, linewidth=1, **kw)
    if ax is None:
        fig, ax = p.draw(figsize=figsize)
    else:
        p.draw(ax=ax)
    return p, ax


def source_note(fig, text="Data: StatsBomb open data (Hudl)", y: float = -0.01):
    """Source line under the figure; pass a lower y when x tick labels are rotated."""
    fig.text(0.01, y, text, ha="left", va="top", fontsize=8, color=INK_2)


_SHORT = {"Lionel Andrés Messi Cuccittini": "Messi", "Pedro González López": "Pedri",
          "Ronald Federico Araújo da Silva": "Araújo", "Sergio Busquets i Burgos": "Busquets",
          "Moriba Kourouma Kourouma": "Ilaix Moriba", "Óscar Mingueza García": "Mingueza",
          "Francisco António Machado Mota de Castro Trincão": "Trincão", "Jordi Alba Ramos": "Jordi Alba",
          "Gerard Piqué Bernabéu": "Piqué", "Marc-André ter Stegen": "ter Stegen", "Anssumane Fati": "Ansu Fati",
          "Martin Braithwaite Christensen": "Braithwaite", "Philippe Coutinho Correia": "Coutinho",
          "Ousmane Dembélé": "Dembélé", "Antoine Griezmann": "Griezmann", "Frenkie de Jong": "De Jong",
          "Sergiño Dest": "Dest", "Sergino Dest": "Dest", "Clément Lenglet": "Lenglet", "Miralem Pjanić": "Pjanić",
          "Neto Murara": "Neto", "Norberto Murara Neto": "Neto", "Samuel Yves Umtiti": "Umtiti",
          "Riqui Puig Martí": "Riqui Puig", "Junior Firpo Adames": "Junior Firpo",
          "Other (pooled)": "Others, pooled (<15 shots each)"}


def short_name(full: str) -> str:
    """Readable display name for StatsBomb's full legal names."""
    if not isinstance(full, str):
        return full
    if full in _SHORT:
        return _SHORT[full]
    parts = full.split()
    return parts[0] if len(parts) == 1 else f"{parts[0][0]}. {parts[-1]}"
