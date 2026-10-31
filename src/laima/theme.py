"""Atrandi report styling, palettes, plotnine themes, and colour scales.

Every figure is styled through this module so that palettes and typography
remain consistent across notebook vignettes. Small discrete scales use Atrandi
brand colours, while larger discrete scales use an extended qualitative
palette. Continuous and diverging scales use brand-based gradients.
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import colormaps
from plotnine import *


__all__ = [
    "ATRANDI_GREY",
    "ATRANDI_BLUE",
    "ATRANDI_RED",
    "ATRANDI_BLACK",
    "PLOT_COLORS",
    "QUAL_COLORS",
    "NA_COLOR",
    "report_theme",
    "report_colors",
    "report_fills",
    "report_color_continuous",
    "report_fill_continuous",
    "report_color_diverging",
    "report_fill_diverging",
    "atrandi_ramp",
    "save_show",
]

## Colours

ATRANDI_GREY = "#b4b4b4"
ATRANDI_BLUE = "#1d469d"
ATRANDI_RED = "#c72128"
ATRANDI_BLACK = "#0a0a0a"

PLOT_COLORS = [
    ATRANDI_GREY,
    ATRANDI_BLUE,
    ATRANDI_RED,
    ATRANDI_BLACK,
]

NA_COLOR = "#e8e8e8"

## Extend the brand palette with distinct tab20 colours for larger scales.
_TAB20 = [mcolors.to_hex(color) for color in colormaps["tab20"].colors]
QUAL_COLORS = list(dict.fromkeys(PLOT_COLORS + _TAB20))


## Fonts etc

_TEXT_SIZE = 10
_TITLE_SIZE = 12
_SUBTITLE_SIZE = 11
_AXIS_TITLE_SIZE = 9
_AXIS_TEXT_SIZE = 8
_LEGEND_TITLE_SIZE = 10
_LEGEND_TEXT_SIZE = 9
_TEXT_FAMILY = "sans-serif"


## Theme

def report_theme() -> theme:
    """Return the shared Atrandi plotnine theme.

    Returns:
        Plotnine theme defining shared typography, backgrounds, grid lines,
        and other report-level styling.
    """
    return theme(
        text=element_text(size=_TEXT_SIZE, family=_TEXT_FAMILY),
        plot_title=element_text(size=_TITLE_SIZE, weight="bold", ha="center"),
        plot_subtitle=element_text(size=_SUBTITLE_SIZE, ha="center"),
        axis_title=element_text(size=_AXIS_TITLE_SIZE, weight="bold"),
        axis_text=element_text(size=_AXIS_TEXT_SIZE),
        legend_title=element_text(size=_LEGEND_TITLE_SIZE, weight="bold"),
        legend_text=element_text(size=_LEGEND_TEXT_SIZE),
        strip_text=element_text(size=_AXIS_TEXT_SIZE, weight="bold"),
        panel_background=element_rect(fill="white"),
        plot_background=element_rect(fill="white"),
        panel_grid_major=element_line(size=0.5, color="grey"),
        panel_grid_minor=element_line(size=0.25, color="lightgrey"),
    )

## Discrete scales

def _qualitative(
    n: int | None = None,
    categories: Sequence | None = None,
) -> list[str] | dict:
    """Return colours for a discrete scale.

    Args:
        n: Number of colours to return. Defaults to the number of Atrandi
            brand colours when `categories` is not provided.
        categories: Optional category labels. If provided, returns a mapping
            from each category to a palette colour and overrides `n`.

    Returns:
        List of colours, or a mapping from category labels to colours.

    Raises:
        ValueError: If the requested number of colours is outside the
            supported qualitative palette range.
    """
    if categories is not None:
        categories = list(categories)
        n = len(categories)

    n = len(PLOT_COLORS) if n is None else n

    if not 1 <= n <= len(QUAL_COLORS):
        raise ValueError(
            f"Discrete palette supports 1–{len(QUAL_COLORS)} colours; got {n}."
        )

    values = QUAL_COLORS[:n]

    if categories is not None:
        return dict(zip(categories, values))

    return values


def report_colors(
    n: int | None = None,
    categories: Sequence | None = None,
    **kwargs,
) -> scale_color_manual:
    """Return an Atrandi discrete colour scale.

    Args:
        n: Number of colours to include in the scale.
        categories: Optional category labels mapped directly to colours.
            If provided, overrides `n`.
        **kwargs: Additional arguments passed to `scale_color_manual`.

    Returns:
        Plotnine manual colour scale.
    """
    kwargs.setdefault("na_value", NA_COLOR)

    return scale_color_manual(
        values=_qualitative(n, categories),
        **kwargs,
    )


def report_fills(
    n: int | None = None,
    categories: Sequence | None = None,
    **kwargs,
) -> scale_fill_manual:
    """Return an Atrandi discrete fill scale.

    Args:
        n: Number of colours to include in the scale.
        categories: Optional category labels mapped directly to colours.
            If provided, overrides `n`.
        **kwargs: Additional arguments passed to `scale_fill_manual`.

    Returns:
        Plotnine manual fill scale.
    """
    kwargs.setdefault("na_value", NA_COLOR)

    return scale_fill_manual(
        values=_qualitative(n, categories),
        **kwargs,
    )


## Continuous scales

def atrandi_ramp(
    n: int,
    colors: Sequence[str] | None = None,
) -> list[str]:
    """Return colours interpolated across an Atrandi-style gradient.

    Args:
        n: Number of colours to generate.
        colors: Optional colour stops used to construct the gradient. Defaults
            to Atrandi blue, grey, and red.

    Returns:
        List of `n` colours as hexadecimal strings.

    Raises:
        ValueError: If `n` is less than one.
    """
    if n < 1:
        raise ValueError(f"`n` must be greater than or equal to 1; got {n}.")

    stops = (
        list(colors)
        if colors is not None
        else [ATRANDI_BLUE, ATRANDI_GREY, ATRANDI_RED]
    )

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "atrandi",
        stops,
        N=max(n, 2),
    )

    return [
        mcolors.to_hex(cmap(i / max(n - 1, 1)))
        for i in range(n)
    ]


def report_color_continuous(**kwargs) -> scale_color_gradient:
    """Return a sequential grey-to-blue colour scale.

    Args:
        **kwargs: Additional arguments passed to `scale_color_gradient`.

    Returns:
        Plotnine continuous colour scale.
    """
    kwargs.setdefault("na_value", NA_COLOR)

    return scale_color_gradient(
        low=ATRANDI_GREY,
        high=ATRANDI_BLUE,
        **kwargs,
    )


def report_fill_continuous(**kwargs) -> scale_fill_gradient:
    """Return a sequential grey-to-blue fill scale.

    Args:
        **kwargs: Additional arguments passed to `scale_fill_gradient`.

    Returns:
        Plotnine continuous fill scale.
    """
    kwargs.setdefault("na_value", NA_COLOR)

    return scale_fill_gradient(
        low=ATRANDI_GREY,
        high=ATRANDI_BLUE,
        **kwargs,
    )


def report_color_diverging(
    midpoint: float = 0.0,
    **kwargs,
) -> scale_color_gradient2:
    """Return a blue-white-red diverging colour scale.

    Args:
        midpoint: Numeric value mapped to the white midpoint of the scale.
        **kwargs: Additional arguments passed to `scale_color_gradient2`.

    Returns:
        Plotnine diverging colour scale.
    """
    kwargs.setdefault("na_value", NA_COLOR)

    return scale_color_gradient2(
        low=ATRANDI_BLUE,
        mid="white",
        high=ATRANDI_RED,
        midpoint=midpoint,
        **kwargs,
    )


def report_fill_diverging(
    midpoint: float = 0.0,
    **kwargs,
) -> scale_fill_gradient2:
    """Return a blue-white-red diverging fill scale.

    Args:
        midpoint: Numeric value mapped to the white midpoint of the scale.
        **kwargs: Additional arguments passed to `scale_fill_gradient2`.

    Returns:
        Plotnine diverging fill scale.
    """
    kwargs.setdefault("na_value", NA_COLOR)

    return scale_fill_gradient2(
        low=ATRANDI_BLUE,
        mid="white",
        high=ATRANDI_RED,
        midpoint=midpoint,
        **kwargs,
    )


## Rendering

def save_show(
    plot: ggplot,
    path: str | None = None,
    show: bool = True,
    **kwargs,
) -> None:
    """Save and/or display a plotnine figure and close opened figures.

    Figures opened while saving or displaying the plot are closed before the
    function returns. Figures that were already open are left untouched.

    Args:
        plot: Plotnine plot to save or display.
        path: Optional output path. If `None`, the plot is not saved.
        show: Whether to display the plot.
        **kwargs: Additional arguments passed to `plot.save`.

    Returns:
        None.
    """
    open_before = set(plt.get_fignums())

    try:
        if path is not None:
            plot.save(path, verbose=False, **kwargs)

        if show:
            plot.show()

    finally:
        ## Close only figures opened during this function call.
        for num in set(plt.get_fignums()) - open_before:
            plt.close(num)
