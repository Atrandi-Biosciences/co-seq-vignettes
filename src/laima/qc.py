"""Basic QC summaries for pipeline output."""

from __future__ import annotations

import mudata as md
import pandas as pd
import numpy as np

from .utility import _get_matrix


def describe(mdata: md.MuData) -> pd.DataFrame:
    """Return a compact overview of modalities in a MuData object.

    The summary reports the number of cells and features, expected feature
    type, available layers, and a short description for each modality.
    Unrecognized modalities are retained with generic annotations.

    Args:
        mdata: MuData object containing one or more modalities.

    Returns:
        DataFrame with one row per modality and columns describing its
        dimensions, feature type, layers, and expected contents.
    """
    feature_types = {
        "snv": "position",
        "indel": "event",
        "amplicon": "amplicon",
        "gene_expression": "gene",
    }
    descriptions = {
        "snv": (
            "Per-cell base depths (AD_*, DP) and genotypes (GT/GQ) at "
            "discovered SNV positions; X is the non-reference read fraction."
        ),
        "indel": (
            "Per-cell read support (AD, REF, OTHER_INDEL, DP) and genotypes "
            "(GT/GQ) for called indels; X is AD / DP."
        ),
        "amplicon": "Per-cell high-quality read counts for targeted amplicons.",
        "gene_expression": "Per-cell cDNA UMI counts at gene level.",
    }

    rows = []

    ## Summarize each modality while retaining unrecognized modality types.
    for name, adata in mdata.mod.items():
        layers = sorted(key for key in adata.layers if isinstance(key, str))

        rows.append({
            "modality": name,
            "n_cells": adata.n_obs,
            "n_features": adata.n_vars,
            "feature_type": feature_types.get(name, "unknown"),
            "layers": ", ".join(layers) or "(X only)",
            "description": descriptions.get(name, "Unrecognized modality."),
        })

    return pd.DataFrame(rows, columns=[
        "modality",
        "n_cells",
        "n_features",
        "feature_type",
        "layers",
        "description",
    ])

def add_amplicon_qc(
    mdata: md.MuData,
    amplicon_mod: str = "amplicon",
    layer: str | None = None,
    total_col: str = "total_counts",
    target_prefix: str = "counts_",
) -> None:
    """Add total and per-target amplicon read counts to modality metadata.

    Counts are calculated from the amplicon count matrix in `.X` or from the
    requested layer. Total counts are stored in `adata.obs[total_col]`, while
    each target is stored as a separate `.obs` column using `target_prefix`
    followed by the target name.

    Args:
        mdata: MuData object containing the amplicon modality.
        amplicon_mod: Name of the amplicon modality in `mdata.mod`.
        layer: Optional amplicon layer to use instead of `.X`.
        total_col: Column name used for total amplicon counts.
        target_prefix: Prefix used for per-target count columns.

    Returns:
        None. The amplicon modality `.obs` is modified in place.

    Raises:
        KeyError: If `amplicon_mod` or the requested layer is absent.
    """
    if amplicon_mod not in mdata.mod:
        raise KeyError(
            f"Modality {amplicon_mod!r} is absent "
            f"(present: {sorted(mdata.mod)})."
        )

    adata = mdata.mod[amplicon_mod]
    matrix = _get_matrix(adata, layer)

    ## Add total read counts across all amplicon targets.
    adata.obs[total_col] = np.asarray(matrix.sum(axis=1)).ravel()

    ## Add one count column per target without densifying the full matrix.
    for i, target in enumerate(adata.var_names):
        counts = matrix[:, i]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()

        adata.obs[f"{target_prefix}{target}"] = np.asarray(counts).ravel()

def summarize_amplicon_qc(
    mdata: md.MuData,
    amplicon_mod: str = "amplicon",
    layer: str | None = None,
    targets: list[str] | None = None,
) -> pd.DataFrame:
    """Summarize per-target amplicon read-count distributions.

    Summary statistics are calculated across cells for each amplicon target
    using `.X` or the requested layer. Normalized interquartile range is
    calculated as `IQR / median`, while robust coefficient of variation is
    calculated as `1.4826 * MAD / median`.

    Args:
        mdata: MuData object containing the amplicon modality.
        amplicon_mod: Name of the amplicon modality in `mdata.mod`.
        layer: Optional amplicon layer to use instead of `.X`.
        targets: Target names to summarize. If `None`, all targets are included.

    Returns:
        DataFrame with one row per target containing the number of cells,
        quartiles, minimum, maximum, interquartile range, normalized
        interquartile range, median absolute deviation, and robust coefficient
        of variation.

    Raises:
        KeyError: If `amplicon_mod`, the requested layer, or any requested
            target is absent.
    """
    if amplicon_mod not in mdata.mod:
        raise KeyError(
            f"Modality {amplicon_mod!r} is absent "
            f"(present: {sorted(mdata.mod)})."
        )

    adata = mdata.mod[amplicon_mod]
    matrix = _get_matrix(adata, layer)

    ## Select requested targets while preserving their order.
    if targets is None:
        targets = list(adata.var_names)
    else:
        missing_targets = [target for target in targets if target not in adata.var_names]
        if missing_targets:
            raise KeyError(
                f"Targets are absent from {amplicon_mod!r}: "
                f"{missing_targets}."
            )

    rows = []

    ## Calculate read-count summaries independently for each target.
    for target in targets:
        target_idx = adata.var_names.get_loc(target)
        counts = matrix[:, target_idx]
        if hasattr(counts, "toarray"):
            counts = counts.toarray()

        counts = np.asarray(counts, dtype=float).ravel()

        q1, median, q3 = np.percentile(counts, [25, 50, 75])
        iqr = q3 - q1
        mad = np.median(np.abs(counts - median))

        normalized_iqr = iqr / median if median > 0 else np.nan
        robust_cv = (1.4826 * mad) / median if median > 0 else np.nan

        rows.append({
            "target": target,
            "n_cells": len(counts),
            "min": counts.min(),
            "q1": q1,
            "median": median,
            "q3": q3,
            "max": counts.max(),
            "iqr": iqr,
            "normalized_iqr": normalized_iqr,
            "mad": mad,
            "robust_cv": robust_cv,
        })

    return pd.DataFrame(rows)