"""Experimental Plotnine visualizations for pipeline genotype QC and exploration."""

from __future__ import annotations

import mudata as md
import numpy as np
import pandas as pd
import plotnine as p9
from plotnine import *

from .experimental_gt import (
    DEFAULT_MIN_GQ,
    pipeline_genotype_table,
    snv_allele_ratio_table,
    summarize_variant_qc,
)
from .theme import report_color_continuous, report_colors, report_fill_diverging, report_theme, ATRANDI_BLUE, ATRANDI_RED, ATRANDI_BLACK


def plot_variant_filter_diagnostics(
    mdata: md.MuData,
    modality: str = "snv",
    min_pseudobulk_vaf: float | None = None,
    min_variant_genotype_cells: int | None = None,
    min_gq: float | None = DEFAULT_MIN_GQ,
    fig_size: tuple[float, float] = (6, 4),
) -> p9.ggplot:
    """Plot confident variant-genotype prevalence against pseudobulk VAF.

    Each point represents one candidate SNV site or indel event. Pseudobulk VAF
    is shown against the number of cells with a confident pipeline
    heterozygous or homozygous-ALT call (`GT` 2/3 and `GQ >= min_gq`), while
    colour indicates the number of reporting callers.

    Args:
        mdata: MuData object containing variant evidence.
        modality: Variant modality, either `"snv"` or `"indel"`.
        min_pseudobulk_vaf: Optional proposed pseudobulk VAF cutoff.
        min_variant_genotype_cells: Optional proposed minimum cells with a
            confident `GT` 2/3 call.
        min_gq: Minimum genotype quality for a confident call.
        fig_size: Plot width and height in inches.

    Returns:
        Plotnine diagnostic scatter plot.

    Raises:
        ValueError: If no candidate variants with positive pseudobulk VAF are
            available.
    """
    data = summarize_variant_qc(mdata, modality=modality, candidates_only=True, min_gq=min_gq)
    data = data.loc[data["pseudobulk_vaf"].notna() & data["pseudobulk_vaf"].gt(0)].copy()

    if data.empty:
        raise ValueError(f"No {modality!r} candidates with positive pseudobulk VAF.")

    plot = (
        ggplot(data, aes(x="pseudobulk_vaf", y="n_variant_genotype", color="n_callers"))
        + geom_point(alpha=0.75, size=2)
        + scale_x_log10()
        + report_color_continuous()
        + report_theme()
        + theme(figure_size=fig_size)
        + labs(
            title=f"{modality.upper()} variant filter diagnostics",
            subtitle=f"{len(data):,} candidate variants",
            x="pseudobulk VAF (log)",
            y=f"cells with GT 2/3, GQ >= {min_gq:g}" if min_gq is not None else "cells with GT 2/3",
            color="callers",
        )
    )

    if min_pseudobulk_vaf is not None:
        plot += geom_vline(xintercept=min_pseudobulk_vaf, linetype="dashed")

    if min_variant_genotype_cells is not None:
        plot += geom_hline(yintercept=min_variant_genotype_cells, linetype="dashed")

    return plot


def plot_variant_lollipop(
    mdata: md.MuData,
    modality: str = "snv",
    amplicons: list[str] | None = None,
    min_pseudobulk_vaf: float | None = None,
    min_variant_genotype_cells: int | None = None,
    min_variant_genotype_fraction: float | None = None,
    min_genotype_call_fraction: float | None = None,
    min_callers: int | None = None,
    min_gq: float | None = DEFAULT_MIN_GQ,
    facet_ncol: int = 3,
    fig_size: tuple[float, float] | None = None,
) -> p9.ggplot:
    """Plot confident variant-genotype prevalence along amplicon coordinates.

    Each lollipop represents one candidate SNV site or indel event. Height is
    the number of cells with a confident `GT` 2/3 call (`GQ >= min_gq`), while
    colour indicates pseudobulk VAF. Positions are 1-based amplicon
    coordinates (`amplicon_pos` for SNVs, `start_pos` for indels).

    Args:
        mdata: MuData object containing variant evidence.
        modality: Variant modality, either `"snv"` or `"indel"`.
        amplicons: Optional amplicon IDs to display. If `None`, all are shown.
        min_pseudobulk_vaf: Optional minimum pseudobulk VAF to display.
        min_variant_genotype_cells: Optional minimum cells with a confident
            `GT` 2/3 call.
        min_variant_genotype_fraction: Optional minimum fraction of confidently
            genotyped cells with `GT` 2/3.
        min_genotype_call_fraction: Optional minimum fraction of cells with a
            confident `GT` 1/2/3 call.
        min_callers: Optional minimum number of callers to display.
        min_gq: Minimum genotype quality for a confident call.
        facet_ncol: Number of amplicon facets per row.
        fig_size: Plot width and height in inches. If `None`, height is scaled
            to the number of amplicons.

    Returns:
        Plotnine faceted lollipop plot with a log-scaled y-axis.

    Raises:
        ValueError: If no pipeline-supported variants remain after filtering.
    """
    data = summarize_variant_qc(mdata, modality=modality, candidates_only=True, min_gq=min_gq)

    if amplicons is not None:
        data = data.loc[data["amplicon_id"].isin(amplicons)]
    if min_pseudobulk_vaf is not None:
        data = data.loc[data["pseudobulk_vaf"] >= min_pseudobulk_vaf]
    if min_variant_genotype_cells is not None:
        data = data.loc[data["n_variant_genotype"] >= min_variant_genotype_cells]
    if min_variant_genotype_fraction is not None:
        data = data.loc[data["variant_genotype_fraction"] >= min_variant_genotype_fraction]
    if min_genotype_call_fraction is not None:
        data = data.loc[data["genotype_call_fraction"] >= min_genotype_call_fraction]
    if min_callers is not None:
        data = data.loc[data["n_callers"] >= min_callers]

    ## Log-scale prevalence requires positive pipeline variant-genotype counts.
    data = data.loc[data["pseudobulk_vaf"].notna() & data["n_variant_genotype"].gt(0)].copy()

    if data.empty:
        raise ValueError("No pipeline-supported variants remain for the lollipop plot.")

    data["baseline"] = 1
    n_amplicons = data["amplicon_id"].nunique()
    if fig_size is None:
        n_rows = int(np.ceil(n_amplicons / facet_ncol))
        fig_size = (10, min(max(3.0, n_rows * 2.0), 20.0))

    plot = (
        ggplot(data, aes(x="position", y="n_variant_genotype"))
        + geom_segment(aes(x="position", xend="position", y="baseline", yend="n_variant_genotype"), color="grey")
        + geom_point(aes(color="pseudobulk_vaf"), size=2.5)
        + scale_y_log10()
        + facet_wrap("~amplicon_id", scales="free_x", ncol=facet_ncol)
        + report_color_continuous()
        + report_theme()
        + theme(figure_size=fig_size, panel_grid_minor=element_blank())
        + labs(
            title=f"{modality.upper()} confident genotype prevalence by amplicon",
            x="amplicon position (1-based)",
            y="cells with GT 2/3 (log)",
            color="pseudobulk VAF",
        )
    )

    return plot


def plot_snv_allele_heatmap(
    mdata: md.MuData,
    features: list[str] | None = None,
    genotypes: pd.Series | None = None,
    snv_mod: str = "snv",
    candidates_only: bool = True,
    top_n: int = 2,
    min_depth: int = 10,
    keep_zero_count_bases: bool = False,
    min_gq: float | None = DEFAULT_MIN_GQ,
    cluster_cells: bool = True,
    max_cells: int | None = 1_000,
    random_state: int = 42,
    fig_size: tuple[float, float] | None = None,
) -> p9.ggplot:
    """Plot read-derived SNV allele ratios with pipeline-GT-based cell ordering.

    Tile values are read-derived allele fractions for visualization only. When
    `cluster_cells=True`, cell order is determined from pipeline `GT` dosage,
    never from allele ratios. Optional genotype-group labels can be shown as an
    annotation strip and are used to group cells before within-group ordering.

    Args:
        mdata: MuData object containing the SNV modality.
        features: SNV sites to display. If `None`, all eligible sites are used.
        genotypes: Optional barcode-indexed pipeline-GT genotype-group labels.
        snv_mod: Name of the SNV modality in `mdata.mod`.
        candidates_only: Whether to restrict displayed sites to candidates.
        top_n: Number of pooled read bases displayed per site, between 1 and 4.
        min_depth: Minimum local depth required for displayed allele ratios.
        keep_zero_count_bases: Whether zero-count top-ranked bases are displayed.
        min_gq: Minimum genotype quality of the pipeline calls used for
            ordering cells.
        cluster_cells: Whether to order cells using pipeline-GT distances.
        max_cells: Maximum number of cells displayed. If `None`, all are shown.
        random_state: Random seed used when subsampling cells.
        fig_size: Plot width and height in inches. If `None`, width is scaled
            to the number of allele columns.

    Returns:
        Plotnine allele-ratio heatmap.

    Raises:
        ValueError: If no pipeline-GT features or informative allele-ratio data
            remain for plotting.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics.pairwise import nan_euclidean_distances

    gt_table = pipeline_genotype_table(
        mdata, modality=snv_mod, features=features, candidates_only=candidates_only, min_gq=min_gq,
    )
    if gt_table.shape[1] == 0:
        raise ValueError("No pipeline-GT SNV features are available for the heatmap.")

    ratio_table, _ = snv_allele_ratio_table(
        mdata,
        features=list(gt_table.columns),
        snv_mod=snv_mod,
        top_n=top_n,
        min_depth=min_depth,
        keep_zero_count_bases=keep_zero_count_bases,
    )

    if ratio_table.empty or ratio_table.shape[1] == 0:
        raise ValueError("No SNV allele-ratio features are available for the heatmap.")

    data = ratio_table.replace([np.inf, -np.inf], np.nan).copy()
    data = data.loc[data.notna().any(axis=1), data.var(axis=0, skipna=True).gt(0)]
    if data.empty:
        raise ValueError("No informative cells or allele-ratio features remain.")

    gt_table = gt_table.reindex(data.index)

    ## Subsample before calculating pipeline-GT distances.
    if max_cells is not None and len(data) > max_cells:
        sampled = data.sample(n=max_cells, random_state=random_state).index
        data = data.loc[sampled]
        gt_table = gt_table.loc[sampled]

    labels = None
    if genotypes is not None:
        labels = genotypes.reindex(data.index).fillna("undetermined")

    def cluster_order(index: pd.Index) -> pd.Index:
        """Return cell order using pipeline-GT dosage only."""
        if len(index) < 3:
            return index

        frame = gt_table.loc[index]
        frame = frame.loc[:, frame.notna().any(axis=0) & frame.var(axis=0, skipna=True).gt(0)]
        if frame.shape[1] == 0:
            return index

        distances = nan_euclidean_distances(frame.to_numpy(dtype=float))
        finite = distances[np.isfinite(distances)]
        fill_value = finite.max() * 1.05 if len(finite) else 1.0
        distances = np.where(np.isfinite(distances), distances, fill_value)
        np.fill_diagonal(distances, 0)

        if np.allclose(distances, 0):
            return index

        tree = linkage(squareform(distances, checks=False), method="average")
        return frame.index[leaves_list(tree)]

    ## Group genotype clusters first, then order within groups by pipeline GT.
    if labels is not None:
        ordered = []
        for genotype in sorted(labels.unique()):
            idx = labels.index[labels.eq(genotype)]
            ordered.extend(cluster_order(idx) if cluster_cells else idx)
        data = data.loc[ordered]
        labels = labels.reindex(data.index)
    elif cluster_cells:
        data = data.loc[cluster_order(data.index)]

    sites = data.columns.get_level_values("site")
    bases = data.columns.get_level_values("base")
    feature_labels = [f"{site}\n{base}" for site, base in zip(sites, bases)]

    ## Convert read-derived allele ratios to long form for geom_tile.
    frames = []
    for x, column in enumerate(data.columns, start=1):
        frames.append(pd.DataFrame({"cell": data.index, "x": x, "ratio": data[column].to_numpy()}))
    plot_data = pd.concat(frames, ignore_index=True)

    cell_position = {cell: idx + 1 for idx, cell in enumerate(data.index)}
    plot_data["y"] = plot_data["cell"].map(cell_position)
    x_left = -0.75 if labels is not None else 0.5

    if fig_size is None:
        fig_size = (min(max(6.0, data.shape[1] * 0.35), 20.0), 8.0)

    plot = (
        ggplot(plot_data, aes(x="x", y="y", fill="ratio"))
        + geom_tile(width=1, height=1)
        + report_fill_diverging(midpoint=0.5)
        + scale_x_continuous(
            breaks=np.arange(1, data.shape[1] + 1), labels=feature_labels,
            limits=(x_left, data.shape[1] + 0.5), expand=(0, 0),
        )
        + scale_y_continuous(limits=(0.5, data.shape[0] + 0.5), breaks=[], expand=(0, 0))
        + report_theme()
        + theme(
            figure_size=fig_size,
            axis_text_x=element_text(rotation=90, ha="right", size=7),
            axis_title_y=element_blank(),
            axis_ticks_major_y=element_blank(),
            panel_grid=element_blank(),
        )
        + labs(title="SNV read-ratio heatmap", subtitle="cell ordering from pipeline GT", x="site / base", fill="read allele fraction")
    )

    ## Separate adjacent SNV loci while keeping bases from each locus grouped.
    boundaries = [idx + 1.5 for idx in range(len(sites) - 1) if sites[idx] != sites[idx + 1]]
    if boundaries:
        plot += geom_vline(xintercept=boundaries, color="white", size=0.5)

    ## Add pipeline-derived genotype-group annotation when supplied.
    if labels is not None:
        annotation = pd.DataFrame({
            "genotype": labels.to_numpy(),
            "x": 0,
            "y": [cell_position[cell] for cell in labels.index],
        })
        plot += geom_point(
            data=annotation,
            mapping=aes(x="x", y="y", color="genotype"),
            inherit_aes=False,
            shape="s",
            size=3,
        )
        plot += report_colors(annotation["genotype"].nunique(dropna=True))

    return plot