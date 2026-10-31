"""Basic Plotnine visualizations for pipeline QC and exploration."""

from __future__ import annotations

import mudata as md
import numpy as np
import pandas as pd
import plotnine as p9
from plotnine import *

from .utility import (
    amplicon_rna_table, _get_matrix
    )
from .theme import (
    report_theme, report_colors, report_color_continuous, 
    ATRANDI_GREY, ATRANDI_BLACK, ATRANDI_BLUE, ATRANDI_RED
    )


def plot_amplicon_vs_rna(
    mdata: md.MuData,
    meta_col: str | None = None,
    amplicon_mod: str = "amplicon",
    rna_mod: str = "gene_expression",
    amplicon_layer: str | None = None,
    rna_layer: str | None = None,
    min_rna_counts: float = 0.0,
    min_amp_counts: float = 0.0,
    rna_guide: int = 1_000,
    amp_guide: int = 100,
    pseudocount: float = 1,
    max_cells: int = 5_000,
    fig_size: tuple[float, float] = (6, 4),
) -> p9.ggplot:
    """Plot amplicon depth against RNA depth per cell.

    Numeric metadata uses a continuous Atrandi blue-grey-red gradient. Categorical,
    boolean, and string metadata uses a discrete colour scale. Metadata is
    looked up in `mdata.obs` first, then in the RNA and amplicon `.obs`.

    A small pseudocount is added before log transformation so zero-count values can
    be displayed. Guide lines are drawn for orientation at the provided thresholds
    for total amplicon reads and UMI counts.

    Args:
        mdata: MuData object containing the amplicon and RNA modalities.
        meta_col: Optional metadata column used to colour points.
        amplicon_mod: Name of the amplicon modality in `mdata.mod`.
        rna_mod: Name of the RNA modality in `mdata.mod`.
        amplicon_layer: Optional amplicon layer to use instead of `.X`.
        rna_layer: Optional RNA layer to use instead of `.X`.
        min_rna_counts: Minimum RNA count used when constructing the plotting table.
        min_amp_counts: Minimum amplicon count used when constructing the plotting
            table.
        rna_guide: RNA-count threshold shown as a vertical guide line.
        amp_guide: Amplicon-read threshold shown as a horizontal guide line.
        pseudocount: Positive value added to counts before log transformation.
        max_cells: Maximum number of cells included in the plotting table.
        fig_size: Plot width and height in inches.

    Returns:
        A Plotnine plot.

    Raises:
        KeyError: If either requested modality or requested layer is unavailable.
        ValueError: If `pseudocount` is not positive.
    """
    if pseudocount <= 0:
        raise ValueError("`pseudocount` must be greater than 0 for log-scaled axes.")

    for mod in (amplicon_mod, rna_mod):
        if mod not in mdata.mod:
            raise KeyError(
                f"Modality {mod!r} is absent (present: {sorted(mdata.mod)})."
            )

    data = amplicon_rna_table(
        mdata,
        amplicon_mod=amplicon_mod,
        rna_mod=rna_mod,
        amplicon_layer=amplicon_layer,
        rna_layer=rna_layer,
        meta_col=meta_col,
        max_cells=max_cells,
        min_rna_counts=min_rna_counts,
        min_amp_counts=min_amp_counts,
        random_state=42,
    )

    ## Add pseudocounts before applying log-scaled axes.
    data["_rna"] = data["total_rna_counts"].astype(float) + pseudocount
    data["_amp"] = data["total_amplicon_counts"].astype(float) + pseudocount

    mapping = (
        aes(x="_rna", y="_amp")
        if meta_col is None
        else aes(x="_rna", y="_amp", color=meta_col)
    )

    plot = (
        ggplot(data, mapping)
        + geom_point(alpha=0.75, size=1)
        + coord_fixed()
        + expand_limits(x=(pseudocount, 1), y=(pseudocount, 1))
        + scale_x_log10()
        + scale_y_log10()
        + geom_hline(yintercept=amp_guide + pseudocount, color="blue", linetype="dashed")
        + geom_vline(xintercept=rna_guide + pseudocount, color="blue", linetype="dashed")
        + report_theme()
        + theme(figure_size=fig_size)
        + labs(
            title="Amplicon reads against RNA counts per cell",
            subtitle=f"showing up to {max_cells:g} cells",
            x=f"RNA counts + {pseudocount:g}",
            y=f"amplicon reads + {pseudocount:g}",
            color=meta_col.replace("_", " ") if meta_col else None,
        )
    )

    ## Apply the shared colour scale when metadata is shown.
    if meta_col is not None:
        is_continuous = (
            pd.api.types.is_numeric_dtype(data[meta_col])
            and not pd.api.types.is_bool_dtype(data[meta_col])
        )
        if is_continuous:
            plot += report_color_continuous()
        else:
            plot += report_colors(data[meta_col].nunique(dropna=True))

    return plot


def plot_knee_curve(
    mdata: md.MuData,
    mod: str = "gene_expression",
    count_col: str = "total_counts",
    layer: str | None = None,
    meta_col: str | None = None,
    count_thr: int = 1_000,
    pseudocount: float = 1,
    random_state: int = 42,
    fig_size: tuple[float, float] = (6, 4),
) -> p9.ggplot:
    """Plot total counts against barcode rank on log-log axes.

    Barcodes are ranked within `mod` from highest to lowest `count_col`. If
    `count_col` is absent from `.obs`, counts are computed from `.X` or the
    requested layer by row sum.

    If `meta_col` is provided, points are coloured by that metadata column. The
    function first looks in `mdata.obs`, then in `mdata.mod[mod].obs`. If an
    `is_cell` column is present in the modality, the number of auto-thresholded
    cells is also annotated.

    Args:
        mdata: MuData object containing the modality to plot.
        mod: Name of the modality in `mdata.mod`.
        count_col: Observation column containing per-barcode counts. If absent,
            counts are computed from `.X` or the requested layer.
        layer: Optional layer to use instead of `.X` when `count_col` is absent.
        meta_col: Optional metadata column used to colour points.
        count_thr: Count threshold used for the guide line and barcode summary.
        pseudocount: Positive value added to counts before log transformation.
        random_state: Random seed used when shuffling point drawing order.
        fig_size: Plot width and height in inches.

    Returns:
        A Plotnine knee-curve plot.

    Raises:
        KeyError: If the requested modality, layer, or metadata column is unavailable.
        ValueError: If `pseudocount` is not positive.
    """
    if pseudocount <= 0:
        raise ValueError("`pseudocount` must be greater than 0 for log-scaled axes.")
    if mod not in mdata.mod:
        raise KeyError(f"Modality {mod!r} is absent (present: {sorted(mdata.mod)}).")

    adata = mdata.mod[mod]

    counts = (
        adata.obs[count_col].to_numpy(dtype=float)
        if count_col in adata.obs.columns
        else np.asarray(_get_matrix(adata, layer).sum(axis=1)).ravel().astype(float)
    )

    data = pd.DataFrame({
        "barcode": adata.obs_names.to_numpy(),
        "total_counts": counts,
    })

    if meta_col is not None:
        if meta_col in mdata.obs.columns:
            data[meta_col] = mdata.obs[meta_col].reindex(adata.obs_names).to_numpy()
        elif meta_col in adata.obs.columns:
            data[meta_col] = adata.obs[meta_col].to_numpy()
        else:
            raise KeyError(
                f"{meta_col!r} is absent from both {mod!r}.obs and mdata.obs."
            )

    data = data.sort_values("total_counts", ascending=False, kind="stable").reset_index(drop=True)
    data["barcode_rank"] = np.arange(1, len(data) + 1, dtype=float)
    data["_rank"] = data["barcode_rank"]
    data["_count"] = data["total_counts"].astype(float) + pseudocount

    ## Count barcodes passing the threshold before randomizing draw order.
    thr_cells = int((data["total_counts"] >= count_thr).sum())
    auto_cells = int(adata.obs["is_cell"].sum()) if "is_cell" in adata.obs.columns else None

    ## Randomize drawing order to minimize overplotting.
    data = data.sample(frac=1, random_state=random_state).reset_index(drop=True)

    mapping = (
        aes(x="_rank", y="_count")
        if meta_col is None
        else aes(x="_rank", y="_count", color=meta_col)
    )

    plot = (
        ggplot(data, mapping)
        + geom_point(alpha=0.75, size=1)
        + scale_x_log10()
        + scale_y_log10()
        + geom_hline(yintercept=count_thr + pseudocount, color="blue", linetype="dashed")
        + annotate(
            "text",
            x=2,
            y=(count_thr + pseudocount) * 1.2,
            label=f"barcodes >= {count_thr:,} counts: {thr_cells:,}",
            color="blue",
            ha="left",
            va="bottom",
            size=8,
        )
        + report_theme()
        + theme(figure_size=fig_size)
        + labs(
            title=f"Knee curve ({mod.replace('_', ' ')})",
            subtitle=f"{len(data):,} barcodes ranked by {count_col}",
            x="barcode rank (log)",
            y=f"{count_col.replace('_', ' ')} + {pseudocount:g} (log)",
            color=meta_col.replace("_", " ") if meta_col else None,
        )
    )

    ## Add the auto-threshold summary when the modality provides `is_cell`.
    if auto_cells is not None:
        plot += annotate(
            "text", x=2, y=10, label=f"barcodes (auto-threshold): {auto_cells:,}",
            color="black", ha="left", va="bottom", size=8,
        )

    ## Apply the shared colour scale when metadata is shown.
    if meta_col is not None:
        is_continuous = (
            pd.api.types.is_numeric_dtype(data[meta_col])
            and not pd.api.types.is_bool_dtype(data[meta_col])
        )
        if is_continuous:
            plot += report_color_continuous()
        else:
            plot += report_colors(data[meta_col].nunique(dropna=True))

    return plot


def plot_umap(
    mdata: md.MuData,
    color_col: str | None = None,
    split_col: str | None = None,
    umap_mod: str = "gene_expression",
    log1p_color: bool = False,
    shuffle: bool = True,
    random_state: int = 42,
    fig_size: tuple[float, float] = (6, 4),
) -> p9.ggplot:
    """Plot a UMAP with optional colour and facet metadata.

    UMAP coordinates are taken from `mdata.mod[umap_mod].obsm["X_umap"]`, as
    produced by the standard Scanpy UMAP workflow.

    `color_col` is searched in `mdata.obs`, then the selected UMAP modality,
    followed by the other available modalities. The first occurrence is used. 
    Numeric colour metadata can optionally be transformed with `log1p`.

    `split_col` must be present in the global `mdata.obs`. It is converted to a
    categorical variable and used to facet the UMAP. If `shuffle=True`, point
    drawing order is randomized to avoid systematic overplotting of one colour
    category by another.

    Args:
        mdata: MuData object containing the UMAP modality and associated metadata.
        color_col: Optional metadata column used to colour points.
        split_col: Optional global metadata column used to facet the plot.
        umap_mod: Name of the modality holding UMAP coordinates in `mdata.mod`.
        log1p_color: Whether to apply `np.log1p` to numeric `color_col` values.
        shuffle: Whether to randomize point drawing order before plotting.
        random_state: Random seed used when shuffling point drawing order.
        fig_size: Plot width and height in inches.

    Returns:
        Plotnine UMAP plot.

    Raises:
        KeyError: If the modality, UMAP coordinates, colour metadata, or split
            metadata is unavailable.
        TypeError: If `log1p_color=True` and `color_col` is not numeric.
        ValueError: If the UMAP embedding has fewer than two dimensions, or
            `log1p_color=True` and `color_col` contains values below -1.
    """
    if umap_mod not in mdata.mod:
        raise KeyError(
            f"Modality {umap_mod!r} is absent "
            f"(present: {sorted(mdata.mod)})."
        )

    adata = mdata.mod[umap_mod]

    if "X_umap" not in adata.obsm:
        raise KeyError(
            f"{umap_mod!r}.obsm does not contain 'X_umap'. "
            "Run a UMAP workflow first."
        )

    umap = np.asarray(adata.obsm["X_umap"])
    if umap.ndim != 2 or umap.shape[1] < 2:
        raise ValueError(
            f"{umap_mod!r}.obsm['X_umap'] must have at least 2 dimensions."
        )

    barcodes = adata.obs_names
    data = pd.DataFrame({
        "barcode": barcodes.to_numpy(),
        "UMAP1": umap[:, 0],
        "UMAP2": umap[:, 1],
    })

    ## Search global metadata first, followed by modality-specific metadata.
    if color_col is not None:
        sources = [mdata.obs, adata.obs]

        for mod in ("amplicon", "snv", "indel"):
            if mod in mdata.mod and mod != umap_mod:
                sources.append(mdata.mod[mod].obs)

        for obs in sources:
            if color_col in obs.columns:
                values = obs[color_col].reindex(barcodes)

                ## Skip sources with no metadata for the UMAP barcodes.
                if values.notna().any():
                    data[color_col] = values.to_numpy()
                    break
        else:
            searched = ["mdata.obs", f"{umap_mod}.obs"]
            searched += [
                f"{mod}.obs"
                for mod in ("amplicon", "snv", "indel")
                if mod in mdata.mod and mod != umap_mod
            ]
            raise KeyError(
                f"{color_col!r} was not found for the UMAP barcodes in "
                f"{', '.join(searched)}."
            )

        ## Optionally log-transform numeric colour metadata.
        if log1p_color:
            if (
                not pd.api.types.is_numeric_dtype(data[color_col])
                or pd.api.types.is_bool_dtype(data[color_col])
            ):
                raise TypeError(
                    f"`log1p_color=True` requires numeric `color_col`; "
                    f"{color_col!r} has dtype {data[color_col].dtype}."
                )

            if (data[color_col].dropna() < 0).any():
                raise ValueError(
                    f"`log1p_color=True` requires {color_col!r} values "
                    "to be greater than or equal to 0."
                )

            data[color_col] = np.log1p(data[color_col])

    if split_col is not None:
        if split_col not in mdata.obs.columns:
            raise KeyError(
                f"{split_col!r} is not present in mdata.obs. "
                "`split_col` must be a global obs column."
            )

        data[split_col] = pd.Categorical(
            mdata.obs[split_col].reindex(barcodes)
        )

    ## Randomize drawing order without changing UMAP coordinates.
    if shuffle:
        data = data.sample(
            frac=1,
            random_state=random_state,
        ).reset_index(drop=True)

    mapping = (
        aes(x="UMAP1", y="UMAP2")
        if color_col is None
        else aes(x="UMAP1", y="UMAP2", color=color_col)
    )

    color_label = color_col.replace("_", " ") if color_col else None
    if color_label is not None and log1p_color:
        color_label = f"log1p {color_label}"

    plot = (
        ggplot(data, mapping)
        + geom_point(alpha=0.75, size=1)
        + coord_fixed()
        + report_theme()
        + theme(
            figure_size=fig_size,
            axis_title=element_blank(),
            axis_text=element_blank(),
            axis_ticks=element_blank(),
        )
        + labs(
            title=f"{umap_mod.replace('_', ' ').capitalize()} UMAP",
            color=color_label,
        )
    )

    ## Apply the shared Atrandi colour scale.
    if color_col is not None:
        is_continuous = (
            pd.api.types.is_numeric_dtype(data[color_col])
            and not pd.api.types.is_bool_dtype(data[color_col])
        )

        if is_continuous:
            plot += report_color_continuous()
        else:
            plot += report_colors(data[color_col].nunique(dropna=True))

    if split_col is not None:
        plot += facet_wrap(f"~{split_col}")

    return plot



def plot_amplicon_counts_by_target(
    mdata: md.MuData,
    amplicon_mod: str = "amplicon",
    layer: str | None = None,
    targets: list[str] | None = None,
    max_cells: int = 5_000,
    pseudocount: float = 1,
    random_state: int = 42,
    fig_size: tuple[float, float] = (8, 3),
) -> p9.ggplot:
    """Plot per-cell amplicon read counts as violin plots by target.

    Each feature in the amplicon modality is treated as a target. By default,
    all targets are shown. A subset can be selected with `targets`.

    Cells are optionally subsampled before converting the count matrix to long
    format. A pseudocount is added so zero-count observations can be shown on a
    logarithmic y-axis.

    Args:
        mdata: MuData object containing the amplicon modality.
        amplicon_mod: Name of the amplicon modality in `mdata.mod`.
        layer: Optional amplicon layer to use instead of `.X`.
        targets: Target names to include. If `None`, all targets are plotted.
        max_cells: Maximum number of cells to include. If the modality contains
            more cells, a reproducible random subset is used.
        pseudocount: Value added to read counts before log transformation.
            Must be greater than zero.
        random_state: Random seed used when subsampling cells.
        fig_size: Plot size as `(width, height)` in inches.

    Returns:
        Plotnine violin plot showing per-cell read counts for each target.

    Raises:
        KeyError: If `amplicon_mod` or the requested layer is absent, or if any
            requested target is absent from the modality.
        ValueError: If `pseudocount` is not positive.
    """
    if amplicon_mod not in mdata.mod:
        raise KeyError(
            f"Modality {amplicon_mod!r} is absent "
            f"(present: {sorted(mdata.mod)})."
        )

    if pseudocount <= 0:
        raise ValueError("`pseudocount` must be greater than zero.")

    adata = mdata.mod[amplicon_mod]

    ## Select requested targets while preserving the provided order.
    if targets is not None:
        missing_targets = [target for target in targets if target not in adata.var_names]
        if missing_targets:
            raise KeyError(
                f"Targets are absent from {amplicon_mod!r}: "
                f"{missing_targets}."
            )
        adata = adata[:, targets]

    ## Subsample cells before expanding the matrix into long format.
    if max_cells is not None and adata.n_obs > max_cells:
        rng = np.random.default_rng(random_state)
        cell_idx = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
        adata = adata[cell_idx].copy()

    ## Convert sparse matrices only after target selection and cell subsampling.
    matrix = _get_matrix(adata, layer)
    counts = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)

    data = pd.DataFrame(counts,
                        index=adata.obs_names,
                        columns=adata.var_names)
    data = (
        data.rename_axis(index="barcode", columns="target")
        .reset_index()
        .melt(id_vars="barcode", var_name="target", value_name="reads")
    )
    data["_reads"] = data["reads"].astype(float) + pseudocount

    plot = (
        ggplot(data, aes(x="target", y="_reads"))
        + geom_violin(scale="width", fill=ATRANDI_GREY)
        + geom_boxplot(width=0.1, outlier_shape=None)
        + scale_y_log10()
        + report_theme()
        + theme(
            figure_size=fig_size,
            axis_text_x=element_text(rotation=45, ha="right"),
        )
        + labs(
            title="Amplicon read counts by target",
            subtitle=f"{adata.n_obs:,} cells",
            x="target",
            y=f"reads + {pseudocount:g} (log)",
        )
    )

    return plot

def plot_amplicon_oncoprint(
    mdata: md.MuData,
    detection_threshold: int,
    modality_expression: str = "gene_expression",
    modality_amplicon: str = "amplicon",
    amplicon_layer: str | None = None,
    detected_color: str = "#4f9747",
    not_detected_color: str = "#d3d3d3",
    all_detected_color: str = "#035B03",
    percent_detected_thresholds: tuple[int, ...] | int = (60, 80),
    fig_size: tuple[float, float] | None = None,
    title: str = "Amplicon detection OncoPrint",
) -> p9.ggplot:
    """Plot per-cell amplicon detection as an OncoPrint-style heatmap.

    Amplicons are considered detected when their read count is greater than
    `detection_threshold`. Cell barcodes from the expression and amplicon
    modalities are combined so that cells absent from the amplicon modality
    are represented as zero-count observations.

    Amplicons are ordered by decreasing detection rate and cell barcodes by
    their detection patterns. Summary rows indicate cells where all amplicons,
    or at least a specified percentage of amplicons, are detected.

    Args:
        mdata: MuData object containing expression and amplicon modalities.
        detection_threshold: Read count above which an amplicon is considered
            detected.
        modality_expression: Name of the expression modality in `mdata.mod`.
        modality_amplicon: Name of the amplicon modality in `mdata.mod`.
        amplicon_layer: Optional amplicon layer to use instead of `.X`.
        detected_color: Fill colour for detected amplicons.
        not_detected_color: Fill colour for undetected amplicons.
        all_detected_color: Fill colour for detected cells in summary rows.
        percent_detected_thresholds: Percentage threshold or thresholds used
            to construct additional summary rows.
        fig_size: Plot size as `(width, height)` in inches. If `None`, a fixed
            width and row-dependent height are used.
        title: Plot title.

    Returns:
        Plotnine OncoPrint-style heatmap.

    Raises:
        KeyError: If either requested modality or the requested layer is absent.
        ValueError: If `detection_threshold` is negative or a percentage
            threshold falls outside the range 0–100.
    """
    if detection_threshold < 0:
        raise ValueError("`detection_threshold` must be non-negative.")

    ## Allow either a single percentage or multiple percentage thresholds.
    if isinstance(percent_detected_thresholds, int):
        percent_detected_thresholds = (percent_detected_thresholds,)

    if any(threshold < 0 or threshold > 100 for threshold in percent_detected_thresholds):
        raise ValueError(
            "`percent_detected_thresholds` values must be between 0 and 100."
        )

    for mod in (modality_expression, modality_amplicon):
        if mod not in mdata.mod:
            raise KeyError(
                f"Modality {mod!r} is absent "
                f"(present: {sorted(mdata.mod)})."
            )

    rna = mdata.mod[modality_expression]
    amp = mdata.mod[modality_amplicon]

    ## Include cells observed in either expression or amplicon data.
    all_barcodes = pd.Index(rna.obs_names).union(amp.obs_names)

    matrix = _get_matrix(amp, amplicon_layer)
    matrix = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
    amp_counts = pd.DataFrame(matrix, index=amp.obs_names, columns=amp.var_names)
    amp_counts = amp_counts.reindex(all_barcodes, fill_value=0).T

    detected = (amp_counts > detection_threshold).astype(int)

    ## Order amplicons from highest to lowest detection rate.
    detection_rate = detected.mean(axis=1).sort_values(ascending=False)
    detected = detected.loc[detection_rate.index]
    detected.columns.name = "barcode"

    summary_row_name = "ALL_DETECTED"

    ## Summarize cells where every amplicon is detected.
    all_detected = (detected.sum(axis=0) == detected.shape[0]).astype(int)
    detected.loc[summary_row_name] = all_detected
    detection_rate.loc[summary_row_name] = all_detected.mean()

    ## Add summary rows for requested fractions of detected amplicons.
    base_detected = detected.drop(index=summary_row_name)
    frac_detected = base_detected.mean(axis=0)

    mostly_row_names = []
    for threshold in sorted(set(percent_detected_thresholds)):
        row_name = f">={threshold}%_DETECTED"
        mostly_detected = (frac_detected >= threshold / 100).astype(int)

        detected.loc[row_name] = mostly_detected
        detection_rate.loc[row_name] = mostly_detected.mean()
        mostly_row_names.append(row_name)

    ## Order cells lexicographically by amplicon detection pattern.
    matrix = detected.to_numpy()
    keys = [-matrix[idx] for idx in range(matrix.shape[0] - 1, -1, -1)]
    detected = detected.iloc[:, np.lexsort(keys)]

    feature_names = [
        target for target in detected.index
        if target not in {summary_row_name, *mostly_row_names}
    ]

    avg_per_feature_reads = amp_counts.loc[feature_names].mean(axis=1)
    avg_per_feature_reads_mean = float(avg_per_feature_reads.mean())

    ## Arrange feature and summary rows with a visual spacer.
    spacer_row_name = ""
    row_order = [
        *feature_names,
        spacer_row_name,
        summary_row_name,
        *mostly_row_names,
    ]

    plot_matrix = detected.copy()
    plot_matrix.loc[spacer_row_name] = np.nan
    plot_matrix = plot_matrix.reindex(row_order)

    ## Convert the detection matrix to long form for geom_tile.
    data = (
        plot_matrix.rename_axis(index="target", columns="barcode")
        .reset_index()
        .melt(id_vars="target", var_name="barcode", value_name="detected")
    )

    barcode_order = list(detected.columns)
    barcode_position = {
        barcode: idx + 1 for idx, barcode in enumerate(barcode_order)
    }
    data["x"] = data["barcode"].map(barcode_position)

    summary_rows = {summary_row_name, *mostly_row_names}

    data["status"] = "not_detected"
    data.loc[data["detected"] == 1, "status"] = "detected"
    data.loc[
        data["target"].isin(summary_rows) & (data["detected"] == 1),
        "status",
    ] = "summary_detected"
    data.loc[data["target"] == spacer_row_name, "status"] = np.nan

    ## Preserve the desired top-to-bottom row order.
    target_order = list(reversed(row_order))
    data["target"] = pd.Categorical(
        data["target"], categories=target_order, ordered=True
    )

    label_targets = [
        target for target in row_order if target != spacer_row_name
    ]
    label_data = pd.DataFrame({
        "target": label_targets,
        "percent": [
            f"{detection_rate.loc[target] * 100:.1f}%"
            for target in label_targets
        ],
        "x": len(barcode_order) + 1.0,
    })
    label_data["target"] = pd.Categorical(
        label_data["target"], categories=target_order, ordered=True
    )

    if fig_size is None:
        fig_size = (12.0, min(max(3.0, len(row_order) * 0.2), 20.0))

    subtitle = (
        f"Avg per-feature reads per barcode: "
        f"{avg_per_feature_reads_mean:,.1f}"
    )

    plot = (
        ggplot(data, aes(x="x", y="target", fill="status"))
        + geom_tile(width=1, height=1)
        + geom_text(
            data=label_data,
            mapping=aes(x="x", y="target", label="percent"),
            inherit_aes=False,
            ha="left",
            size=8,
        )
        + scale_fill_manual(
            values={
                "not_detected": not_detected_color,
                "detected": detected_color,
                "summary_detected": all_detected_color,
            },
            na_value="white",
        )
        + scale_x_continuous(
            limits=(0.5, len(barcode_order) + 2.5),
            breaks=[],
        )
        + report_theme()
        + theme(
            figure_size=fig_size,
            axis_title_y=element_blank(),
            axis_ticks=element_blank(),
            panel_grid=element_blank(),
            legend_position="none",
        )
        + labs(
            title=title,
            subtitle=subtitle,
            x=f"Cell barcodes (n={len(barcode_order):,})",
        )
    )

    return plot

