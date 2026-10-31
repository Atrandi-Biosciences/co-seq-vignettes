"""Small analysis helpers used by the customer vignette."""

from __future__ import annotations

import mudata as md
import numpy as np
import pandas as pd


def _get_matrix(adata, layer: str | None = None):
    """Return `.X` or a requested AnnData layer."""
    if layer is None:
        return adata.X

    if layer not in adata.layers:
        raise KeyError(
            f"Layer {layer!r} is absent "
            f"(available: {sorted(adata.layers.keys())})."
        )

    return adata.layers[layer]


def amplicon_rna_table(
    mdata: md.MuData,
    amplicon_mod: str = "amplicon",
    rna_mod: str = "gene_expression",
    amplicon_layer: str | None = None,
    rna_layer: str | None = None,
    meta_col: str | None = None,
    max_cells: int = 5_000,
    min_rna_counts: float = 0.0,
    min_amp_counts: float = 0.0,
    random_state: int = 0,
) -> pd.DataFrame:
    """Build a per-cell table of amplicon and RNA sequencing depth.

    Only barcodes shared between the amplicon and RNA modalities are included.
    Cells below either count threshold are removed before optional subsampling.

    If `meta_col` is provided, metadata are searched in global `mdata.obs`,
    followed by the RNA and amplicon modality `.obs` tables.

    Args:
        mdata: MuData object containing amplicon and RNA modalities.
        amplicon_mod: Name of the amplicon modality in `mdata.mod`.
        rna_mod: Name of the RNA modality in `mdata.mod`.
        amplicon_layer: Optional amplicon layer to use instead of `.X`.
        rna_layer: Optional RNA layer to use instead of `.X`.
        meta_col: Optional metadata column to include in the output.
        max_cells: Maximum number of cells to retain after filtering.
        min_rna_counts: Minimum total RNA counts required per cell.
        min_amp_counts: Minimum total amplicon counts required per cell.
        random_state: Random seed used when subsampling cells.

    Returns:
        DataFrame containing barcode, total amplicon counts, total RNA counts,
        and optionally the requested metadata column.

    Raises:
        KeyError: If a requested modality, layer, or metadata column is absent.
        ValueError: If the modalities share no barcodes, `max_cells` is not
            positive, or a count threshold is negative.
    """
    for mod in (amplicon_mod, rna_mod):
        if mod not in mdata.mod:
            raise KeyError(
                f"Modality {mod!r} is absent "
                f"(present: {sorted(mdata.mod)})."
            )

    if max_cells <= 0:
        raise ValueError("`max_cells` must be greater than zero.")

    if min_rna_counts < 0 or min_amp_counts < 0:
        raise ValueError("Count thresholds must be greater than or equal to zero.")

    amp = mdata.mod[amplicon_mod]
    rna = mdata.mod[rna_mod]

    shared = amp.obs_names.intersection(rna.obs_names)
    if shared.empty:
        raise ValueError(
            f"{amplicon_mod!r} and {rna_mod!r} share no barcodes."
        )

    amp_obs = amp.obs.loc[shared]
    rna_obs = rna.obs.loc[shared]

    ## Calculate sequencing depth for shared cells.
    amp_counts = np.asarray(
        _get_matrix(amp[shared], amplicon_layer).sum(axis=1)
    ).ravel().astype(float)
    rna_counts = np.asarray(
        _get_matrix(rna[shared], rna_layer).sum(axis=1)
    ).ravel().astype(float)

    frame = pd.DataFrame({
        "barcode": shared.to_numpy(),
        "total_amplicon_counts": amp_counts,
        "total_rna_counts": rna_counts,
    })

    ## Propagate optional metadata using the documented source priority.
    if meta_col is not None:
        if meta_col in mdata.obs.columns:
            frame[meta_col] = mdata.obs[meta_col].reindex(shared).to_numpy()
        elif meta_col in rna_obs.columns:
            frame[meta_col] = rna_obs[meta_col].to_numpy()
        elif meta_col in amp_obs.columns:
            frame[meta_col] = amp_obs[meta_col].to_numpy()
        else:
            raise KeyError(
                f"{meta_col!r} is absent from mdata.obs, "
                f"{rna_mod!r}.obs, and {amplicon_mod!r}.obs."
            )

    ## Apply sequencing-depth thresholds before subsampling.
    keep = (
        (frame["total_rna_counts"] >= min_rna_counts)
        & (frame["total_amplicon_counts"] >= min_amp_counts)
    )
    frame = frame.loc[keep].copy()

    if frame.empty:
        return frame.reset_index(drop=True)

    ## Reproducibly cap the number of cells returned.
    if len(frame) > max_cells:
        frame = frame.sample(n=max_cells, random_state=random_state)

    return frame.reset_index(drop=True)