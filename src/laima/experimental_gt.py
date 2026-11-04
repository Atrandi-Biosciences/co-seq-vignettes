"""Experimental variant QC and genotype-clustering helpers.

These helpers read the ``snv`` and ``indel`` modalities written by Uniflow
>= v0.4.1. Their genotype contract, as documented in
the Uniflow genotyping guide (``docs/genotype.md``), is:

- ``layers["GT"]`` is a dense integer array: ``-1`` not genotyped,
  ``1`` homozygous reference, ``2`` heterozygous, ``3`` homozygous ALT.
  ``0`` and ``4`` are never written.
- ``layers["GQ"]`` is a dense float array, ``NaN`` exactly where ``GT == -1``.
  A ``GQ`` of 0 is a real value.
- Low-quality genotypes keep their ``GT`` code. A confident genotype is
  ``GT in (1, 2, 3) and GQ >= min_gq``.
- Indel non-carriers are genotyped: a cell whose reads span the indel anchor
  without carrying the indel is normally called homozygous reference.

All functions assume the variant modalities were already subset to the
barcodes the user considers cells.

Genotype clustering (`cluster_genotypes_mixture`) works on per-cell allele
read counts (`AD_*` layers for SNVs, `AD`/`REF` for indels) with Uniflow's
beta-binomial genotype model. It handles both donor mixtures (groups differing
at many sites) and clonal samples (groups differing at one or a few sites),
labels genotype doublets and returns cluster genotypes for
`clone_tree_from_genotypes`.
"""

from __future__ import annotations

import time

import mudata as md
import numpy as np
import pandas as pd
from scipy.special import betaln, logsumexp

from .utility import _get_matrix


GT_NOT_GENOTYPED = -1
GT_HOM_REF = 1
GT_HET = 2
GT_HOM_ALT = 3

GT_ENCODING = {
    GT_NOT_GENOTYPED: "not_genotyped",
    GT_HOM_REF: "hom_ref",
    GT_HET: "het",
    GT_HOM_ALT: "hom_alt",
}
GT_DOSAGE = {GT_HOM_REF: 0.0, GT_HET: 0.5, GT_HOM_ALT: 1.0}

#: Pipeline threshold below which a genotype is labelled ``lowGQ``.
DEFAULT_MIN_GQ = 28

_LEGACY_HINT = (
    "This looks like a Uniflow < 0.4.1 object (GT 0 = no-call, low-GQ calls "
    "written as 0). This version of laima expects the Uniflow >= 0.4.1 "
    "encoding (-1 not genotyped, 1/2/3 genotyped, GQ NaN where GT is -1). "
    "Re-process the data with a current Uniflow release."
)


## -----------------------------------------------------------------------------
## Internal helpers
## -----------------------------------------------------------------------------


def _require_modality(mdata: md.MuData, modality: str) -> None:
    if modality not in ("snv", "indel"):
        raise ValueError("`modality` must be 'snv' or 'indel'.")
    if modality not in mdata.mod:
        raise KeyError(
            f"Modality {modality!r} is absent (present: {sorted(mdata.mod)}). "
            "Variant modalities are only written when Uniflow runs with "
            "variant calling enabled."
        )


def _validate_min_gq(min_gq: float | None) -> None:
    if min_gq is not None and not 0 <= min_gq <= 99:
        raise ValueError("`min_gq` must be between 0 and 99, or `None`.")


def _dense(matrix) -> np.ndarray:
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def _genotype_layers(adata, modality: str) -> tuple[np.ndarray, np.ndarray]:
    """Return validated dense `GT` and `GQ` arrays for a variant modality."""
    for layer in ("GT", "GQ"):
        if layer not in adata.layers:
            raise KeyError(f"{modality!r}.layers does not contain {layer!r}.")

    gt = adata.layers["GT"]
    if hasattr(gt, "tocoo"):
        ## Current Uniflow writes GT dense; sparse GT implies implicit 0 codes.
        raise ValueError(f"{modality!r}.layers['GT'] is sparse. {_LEGACY_HINT}")

    gt = np.asarray(gt)
    invalid = sorted(set(np.unique(gt).tolist()) - set(GT_ENCODING))
    if invalid:
        hint = f" {_LEGACY_HINT}" if 0 in invalid else ""
        raise ValueError(
            f"{modality!r}.layers['GT'] contains unsupported codes: {invalid}.{hint}"
        )

    gq = np.asarray(_dense(adata.layers["GQ"]), dtype=float)
    if gq.shape != gt.shape:
        raise ValueError(f"{modality!r} GT and GQ layers have different shapes.")

    return gt, gq


def _confident(gt: np.ndarray, gq: np.ndarray, min_gq: float | None) -> np.ndarray:
    """Boolean mask of genotyped entries passing the GQ threshold."""
    genotyped = gt > 0
    if min_gq is None:
        return genotyped
    with np.errstate(invalid="ignore"):
        return genotyped & (gq >= min_gq)


def _var_column(adata, column: str) -> pd.Series:
    if column in adata.var.columns:
        return adata.var[column]
    return pd.Series(np.nan, index=adata.var_names)


## -----------------------------------------------------------------------------
## Feature-level QC
## -----------------------------------------------------------------------------


def summarize_variant_qc(
    mdata: md.MuData,
    modality: str = "snv",
    candidates_only: bool = False,
    min_gq: float | None = DEFAULT_MIN_GQ,
    min_cell_depth: int = 1,
    min_variant_reads: int = 1,
) -> pd.DataFrame:
    """Summarize per-feature genotype calls and orthogonal read evidence.

    Pipeline `GT` is the per-cell genotype call. A call counts as confident
    when `GT` is 1, 2 or 3 and `GQ >= min_gq`; genotyped calls below the
    threshold are counted separately in `n_low_gq`. Read support is reported
    independently of genotypes and is never used to replace a genotype.

    Args:
        mdata: MuData object containing variant modalities, subset to cells.
        modality: Variant modality, either `"snv"` or `"indel"`.
        candidates_only: <placeholder for future targeted site subset>.
        min_gq: Minimum genotype quality for a confident call. `None` keeps
            every genotyped call (not recommended).
        min_cell_depth: Minimum `DP` for a cell to count as covered.
        min_variant_reads: Minimum variant reads for a read-supporting cell.
            For SNVs, reads of the pooled major non-reference base are used.

    Returns:
        DataFrame with one row per site or event: annotation, pseudobulk
        evidence, confident genotype counts, not-genotyped and low-GQ counts,
        coverage, and exact read support.

    Raises:
        KeyError: If required modalities, columns, or layers are absent.
        ValueError: If arguments or GT codes are invalid.
    """
    _require_modality(mdata, modality)
    _validate_min_gq(min_gq)
    if min_cell_depth < 1:
        raise ValueError("`min_cell_depth` must be at least 1.")
    if min_variant_reads < 1:
        raise ValueError("`min_variant_reads` must be at least 1.")

    adata = mdata.mod[modality]
    if "DP" not in adata.layers:
        raise KeyError(f"{modality!r}.layers does not contain 'DP'.")

    gt, gq = _genotype_layers(adata, modality)
    confident = _confident(gt, gq, min_gq)

    n_hom_ref = (confident & (gt == GT_HOM_REF)).sum(axis=0)
    n_het = (confident & (gt == GT_HET)).sum(axis=0)
    n_hom_alt = (confident & (gt == GT_HOM_ALT)).sum(axis=0)
    n_genotyped = n_hom_ref + n_het + n_hom_alt
    n_variant_genotype = n_het + n_hom_alt
    n_not_genotyped = (gt == GT_NOT_GENOTYPED).sum(axis=0)
    n_low_gq = ((gt > 0) & ~confident).sum(axis=0)

    ## Read evidence across all cells present in the variant modality.
    dp = adata.layers["DP"]
    covered = dp >= min_cell_depth
    n_covered = np.asarray(covered.sum(axis=0)).ravel().astype(int)
    n_read_support = np.zeros(adata.n_vars, dtype=int)

    if modality == "snv":
        if "pseudobulk_major_nonref" not in adata.var.columns:
            raise KeyError("'snv'.var does not contain 'pseudobulk_major_nonref'.")
        major_nonref = adata.var["pseudobulk_major_nonref"].astype("string")

        ## Count reads of the exact pooled major non-reference base.
        for base in ("A", "C", "G", "T"):
            layer = f"AD_{base}"
            if layer not in adata.layers:
                raise KeyError(f"'snv'.layers does not contain {layer!r}.")
            feature_idx = np.flatnonzero(major_nonref.eq(base).fillna(False).to_numpy())
            if len(feature_idx) == 0:
                continue
            ad = adata.layers[layer][:, feature_idx]
            depth_pass = dp[:, feature_idx] >= min_cell_depth
            support = ad >= min_variant_reads
            support = (
                support.multiply(depth_pass)
                if hasattr(support, "multiply")
                else support & depth_pass
            )
            n_read_support[feature_idx] = np.asarray(support.sum(axis=0)).ravel().astype(int)

        candidate_col, position_col = "is_candidate_variant", "amplicon_pos"
    else:
        if "AD" not in adata.layers:
            raise KeyError("'indel'.layers does not contain 'AD'.")
        support = adata.layers["AD"] >= min_variant_reads
        support = support.multiply(covered) if hasattr(support, "multiply") else support & covered
        n_read_support = np.asarray(support.sum(axis=0)).ravel().astype(int)
        candidate_col, position_col = "is_candidate_indel", "start_pos"

    for column in (candidate_col, "amplicon_id", position_col):
        if column not in adata.var.columns:
            raise KeyError(f"{modality!r}.var does not contain {column!r}.")

    n_cells = adata.n_obs
    variant_genotype_fraction = np.divide(
        n_variant_genotype,
        n_genotyped,
        out=np.full(adata.n_vars, np.nan, dtype=float),
        where=n_genotyped > 0,
    )

    data = pd.DataFrame({
        "feature": adata.var_names,
        "modality": modality,
        "amplicon_id": adata.var["amplicon_id"].to_numpy(),
        "position": adata.var[position_col].to_numpy(),
        "pseudobulk_vaf": _var_column(adata, "pseudobulk_nonref_vaf").to_numpy(),
        "pseudobulk_depth": _var_column(adata, "pseudobulk_depth").to_numpy(),
        "n_callers": _var_column(adata, "n_callers").to_numpy(),
        "n_cells_evaluated": n_cells,
        "n_cells_genotyped": n_genotyped,
        "genotype_call_fraction": n_genotyped / max(n_cells, 1),
        "n_hom_ref": n_hom_ref,
        "n_het": n_het,
        "n_hom_alt": n_hom_alt,
        "n_variant_genotype": n_variant_genotype,
        "variant_genotype_fraction": variant_genotype_fraction,
        "n_not_genotyped": n_not_genotyped,
        "n_low_gq": n_low_gq,
        "n_cells_covered": n_covered,
        "coverage_fraction": n_covered / max(n_cells, 1),
        "n_cells_read_supporting_exact": n_read_support,
        "read_support_fraction": n_read_support / max(n_cells, 1),
        "is_candidate": adata.var[candidate_col].to_numpy(),
        "is_measured": _var_column(adata, "is_measured").to_numpy(),
    })

    if modality == "snv":
        data["ref"] = adata.var["ref_base"].to_numpy()
        data["alt"] = adata.var["pseudobulk_major_nonref"].to_numpy()
        data["variant"] = data["ref"].astype("string") + ">" + data["alt"].astype("string")
        data["event_type"] = pd.NA
        data["qc_pass"] = pd.NA
    else:
        data["ref"] = adata.var["ref_seq"].to_numpy()
        data["alt"] = adata.var["alt_seq"].to_numpy()
        data["variant"] = _var_column(adata, "event_id").to_numpy()
        data["event_type"] = adata.var["event_type"].to_numpy()
        data["qc_pass"] = _var_column(adata, "event_qc_pass").to_numpy()

    if candidates_only:
        data = data.loc[pd.Series(data["is_candidate"]).fillna(False).astype(bool).to_numpy()]

    data = data.sort_values(["amplicon_id", "position", "feature"], kind="stable").reset_index(drop=True)
    data.attrs["min_gq"] = min_gq
    return data


def filter_variant_features(
    mdata: md.MuData,
    modality: str = "snv",
    min_gq: float | None = DEFAULT_MIN_GQ,
    min_callable_fraction: float | None = 0.5,
    min_supporting_cells: int | None = 3,
    min_supporting_fraction: float | None = 0.01,
    min_pseudobulk_vaf: float | None = None,
    min_callers: int | None = None,
    require_candidate: bool = False,
    require_qc_pass: bool | None = None,
    require_measured: bool = True,
):
    """Subset a variant modality to features passing genotype-based QC.

    For both SNVs and indels, callability is the fraction of cells with a
    confident genotype (`GT` 1/2/3 and `GQ >= min_gq`), and support is the
    number and fraction of confidently genotyped cells that are heterozygous
    or homozygous ALT.
    
    Args:
        mdata: MuData object containing variant evidence, subset to cells.
        modality: Variant modality, either `"snv"` or `"indel"`.
        min_gq: Minimum genotype quality for a confident call.
        min_callable_fraction: Minimum fraction of cells with a confident call.
        min_supporting_cells: Minimum confidently called variant cells.
        min_supporting_fraction: Minimum fraction of confidently called cells
            that carry the variant.
        min_pseudobulk_vaf: Optional minimum pseudobulk non-reference VAF.
        min_callers: Optional minimum number of reporting callers.
        require_candidate: <placeholder for future targeted site subset>
        require_qc_pass: Whether `event_qc_pass` must be true. Defaults to
            `True` for indels and `False` for SNVs, which have no such flag.
        require_measured: Whether `is_measured` must be true when present.

    Returns:
        Copy of the selected SNV or indel AnnData modality.

    Raises:
        KeyError: If requested QC information is unavailable.
        ValueError: If arguments are invalid.
    """
    _require_modality(mdata, modality)
    if min_callable_fraction is not None and not 0 <= min_callable_fraction <= 1:
        raise ValueError("`min_callable_fraction` must be between 0 and 1.")
    if min_supporting_cells is not None and min_supporting_cells < 0:
        raise ValueError("`min_supporting_cells` must be non-negative.")
    if min_supporting_fraction is not None and not 0 <= min_supporting_fraction <= 1:
        raise ValueError("`min_supporting_fraction` must be between 0 and 1.")
    if min_pseudobulk_vaf is not None and min_pseudobulk_vaf < 0:
        raise ValueError("`min_pseudobulk_vaf` must be non-negative.")
    if min_callers is not None and min_callers < 0:
        raise ValueError("`min_callers` must be non-negative.")

    summary = summarize_variant_qc(mdata, modality=modality, candidates_only=False, min_gq=min_gq)
    keep = pd.Series(True, index=summary.index)

    if require_candidate:
        keep &= summary["is_candidate"].fillna(False).astype(bool)
    if require_measured and summary["is_measured"].notna().any():
        keep &= summary["is_measured"].fillna(False).astype(bool)
    if min_callable_fraction is not None:
        keep &= summary["genotype_call_fraction"] >= min_callable_fraction
    if min_supporting_cells is not None:
        keep &= summary["n_variant_genotype"] >= min_supporting_cells
    if min_supporting_fraction is not None:
        keep &= summary["variant_genotype_fraction"].fillna(0) >= min_supporting_fraction
    if min_pseudobulk_vaf is not None:
        if summary["pseudobulk_vaf"].isna().all():
            raise KeyError(f"No pseudobulk VAF annotation is available for {modality!r}.")
        keep &= summary["pseudobulk_vaf"] >= min_pseudobulk_vaf
    if min_callers is not None:
        if summary["n_callers"].isna().all():
            raise KeyError(f"No caller-count annotation is available for {modality!r}.")
        keep &= summary["n_callers"] >= min_callers

    if require_qc_pass is None:
        require_qc_pass = modality == "indel"
    if require_qc_pass:
        if summary["qc_pass"].isna().all():
            raise KeyError(f"No QC-pass annotation is available for {modality!r}.")
        keep &= summary["qc_pass"].fillna(False).astype(bool)

    selected = set(summary.loc[keep, "feature"])
    adata = mdata.mod[modality]

    ## Preserve the original feature order.
    features = [feature for feature in adata.var_names if feature in selected]
    return adata[:, features].copy()


## -----------------------------------------------------------------------------
## Cell-level genotype tables
## -----------------------------------------------------------------------------


def pipeline_genotype_table(
    mdata: md.MuData,
    modality: str = "snv",
    features: list[str] | None = None,
    candidates_only: bool = False,
    min_gq: float | None = DEFAULT_MIN_GQ,
) -> pd.DataFrame:
    """Convert pipeline GT calls to a cell-by-feature genotype dosage table.

    Confident calls are encoded as hom-ref = 0.0, het = 0.5 and
    hom-alt = 1.0. Not-genotyped entries (`GT` -1) and genotypes with
    `GQ < min_gq` are missing (`NaN`). The dosage is a categorical encoding of
    the pipeline call, not a read ratio.

    Args:
        mdata: MuData object containing a variant modality with `GT`/`GQ`.
        modality: Variant modality, either `"snv"` or `"indel"`.
        features: Features to include. If `None`, all eligible features are used.
        candidates_only: <placeholder for future targeted site subset>
        min_gq: Minimum genotype quality for a call to be kept.

    Returns:
        Cell-by-feature DataFrame of genotype dosages.

    Raises:
        KeyError: If the modality, layers, candidate flag, or features are absent.
        ValueError: If arguments or GT codes are invalid.
    """
    _require_modality(mdata, modality)
    _validate_min_gq(min_gq)

    adata = mdata.mod[modality]
    gt, gq = _genotype_layers(adata, modality)
    candidate_col = "is_candidate_variant" if modality == "snv" else "is_candidate_indel"

    if features is None:
        features = list(adata.var_names)
    else:
        features = list(features)
        missing = [feature for feature in features if feature not in adata.var_names]
        if missing:
            raise KeyError(f"{modality.upper()} features are absent: {missing}.")

    if candidates_only:
        if candidate_col not in adata.var.columns:
            raise KeyError(f"{modality!r}.var does not contain {candidate_col!r}.")
        candidates = adata.var[candidate_col].fillna(False).astype(bool)
        candidate_set = set(adata.var_names[candidates.to_numpy()])
        features = [feature for feature in features if feature in candidate_set]

    feature_idx = adata.var_names.get_indexer(features)
    gt_sub, gq_sub = gt[:, feature_idx], gq[:, feature_idx]
    confident = _confident(gt_sub, gq_sub, min_gq)

    dosage = np.full(gt_sub.shape, np.nan, dtype=np.float32)
    for code, value in GT_DOSAGE.items():
        dosage[confident & (gt_sub == code)] = value

    table = pd.DataFrame(dosage, index=adata.obs_names, columns=features)
    table.attrs["genotype_source"] = "pipeline_GT"
    table.attrs["modality"] = modality
    table.attrs["min_gq"] = min_gq
    table.attrs["gt_encoding"] = GT_ENCODING.copy()
    table.attrs["dosage_encoding"] = {"hom_ref": 0.0, "het": 0.5, "hom_alt": 1.0}
    return table


def snv_allele_ratio_table(
    mdata: md.MuData,
    features: list[str] | None = None,
    snv_mod: str = "snv",
    top_n: int = 2,
    min_depth: int = 10,
    keep_zero_count_bases: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build read-derived per-cell allele ratios for SNV QC/visualization.

    Bases are ranked independently at each site using pooled `AD_A`..`AD_T`
    counts across cells. Per-cell ratios are base depth divided by `DP`
    (`AD_A + AD_C + AD_G + AD_T`; reads in `AD_N` are excluded). These ratios
    are not genotype calls; `cluster_genotypes_mixture` models the raw allele
    read counts instead.

    Args:
        mdata: MuData object containing an SNV modality.
        features: SNV sites to include. If `None`, all SNV features are used.
        snv_mod: Name of the SNV modality in `mdata.mod`.
        top_n: Number of pooled bases retained per site, between 1 and 4.
        min_depth: Minimum `DP` required for per-cell allele ratios.
        keep_zero_count_bases: Whether top-ranked bases with zero pooled reads
            should be retained.

    Returns:
        Tuple of the cell-by-allele ratio table and the pooled base ranking.

    Raises:
        KeyError: If required modality, layers, or features are absent.
        ValueError: If `top_n` or `min_depth` is invalid.
    """
    if not 1 <= top_n <= 4:
        raise ValueError("`top_n` must be between 1 and 4.")
    if min_depth < 1:
        raise ValueError("`min_depth` must be at least 1.")
    if snv_mod not in mdata.mod:
        raise KeyError(f"Modality {snv_mod!r} is absent (present: {sorted(mdata.mod)}).")

    snv = mdata.mod[snv_mod]
    required_layers = ["DP", "AD_A", "AD_C", "AD_G", "AD_T"]
    missing_layers = [layer for layer in required_layers if layer not in snv.layers]
    if missing_layers:
        raise KeyError(f"{snv_mod!r}.layers is missing: {missing_layers}.")

    features = list(snv.var_names) if features is None else list(features)
    missing_features = [feature for feature in features if feature not in snv.var_names]
    if missing_features:
        raise KeyError(f"SNV features are absent: {missing_features}.")

    cells = snv.obs_names
    feature_idx = snv.var_names.get_indexer(features)
    bases = np.array(["A", "C", "G", "T"])
    pooled = np.zeros((len(features), len(bases)), dtype=float)

    ## Rank bases using pooled raw reads rather than mean per-cell ratios.
    for base_idx, base in enumerate(bases):
        counts = snv.layers[f"AD_{base}"][:, feature_idx]
        pooled[:, base_idx] = np.asarray(counts.sum(axis=0)).ravel()

    rank_idx = np.argsort(-pooled, axis=1, kind="stable")
    ranking = pd.DataFrame([
        {"site": feature, "base": bases[base_idx], "pooled_reads": pooled[site_idx, base_idx], "rank": rank}
        for site_idx, feature in enumerate(features)
        for rank, base_idx in enumerate(rank_idx[site_idx], start=1)
    ])

    ratios = {}
    dp_matrix = snv.layers["DP"]

    for site_idx, feature in enumerate(features):
        dp = np.asarray(_dense(dp_matrix[:, feature_idx[site_idx]]), dtype=float).ravel()
        covered = dp >= min_depth

        for rank in range(top_n):
            base_idx = rank_idx[site_idx, rank]
            base = bases[base_idx]
            if pooled[site_idx, base_idx] == 0 and not keep_zero_count_bases:
                continue

            counts = np.asarray(
                _dense(snv.layers[f"AD_{base}"][:, feature_idx[site_idx]]), dtype=float
            ).ravel()
            ratio = np.full(len(cells), np.nan)
            ratio[covered] = counts[covered] / dp[covered]
            ratios[(feature, base)] = ratio

    ratio_table = pd.DataFrame(ratios, index=cells)
    if ratios:
        ratio_table.columns = pd.MultiIndex.from_tuples(ratio_table.columns, names=["site", "base"])
    ratio_table.attrs["data_source"] = "read_allele_ratios"
    return ratio_table, ranking


## -----------------------------------------------------------------------------
## Genotype clustering: read-level beta-binomial mixture
## -----------------------------------------------------------------------------
##
## Method:
##
## 1. Feature screen: keep measured sites where at least `min_cluster_cells`
##    cells show confident read-level evidence for a genotype that differs from
##    the site-majority genotype (absolute count, no pooled-VAF threshold).
## 2. Likelihood: beta-binomial (rho = 0.091 as in Uniflow) with
##    theta_ref = eps_lo[j], theta_het = 0.5, theta_hom = 1 - eps_hi[j]; the
##    errors are estimated per site from the data. The het arm is an
##    allelic-dropout mixture (1 - ado_j) BB(0.5; rho_j) + ado_j/2 [BB(ref) + BB(hom)].
##    ado_j (symmetric dropout, shrunk toward the library-wide median) and rho_j
##    (het overdispersion, trimmed method of moments) are re-estimated per site
##    from cells in het clusters after every accepted split.
## 3. Discovery: start with one cluster. A candidate split is "cells of cluster k
##    whose reads support genotype g' at site j" (one mutation or LOH event).
##    Candidates are scored in closed form on the differing site, refined by EM
##    over all sites in score order, and the best is accepted if the integrated
##    completed likelihood (ICL, default) or BIC improves and the new cluster has
##    at least `min_cluster_cells` cells.
## 4. Doublets: a cluster whose genotype equals the doublet call of two larger
##    clusters (same genotype where they agree, het where they differ) is
##    removed; under infinite sites a real clone cannot carry this pattern. The
##    final assignment includes one doublet component per cluster pair with
##    theta = (theta_a + theta_b) / 2 and total prior `doublet_rate`.
## 5. Labels: `G1`, `G2`, ... by decreasing size; `doublet` if the doublet
##    posterior wins; `undetermined` below `min_posterior` or with fewer than
##    `min_covered_sites` covered informative sites.
##
## Benchmark (synthetic tumour built from the two-donor PBMC mixture, 8 subclones
## of 0.35-21% of cells, 77 simulated datasets): all groups recovered in the main
## design (ARI 0.98, 8/8 tree edges), 257/264 groups in random trees; k = 2 on
## the real two-donor mixture and k = 1 without clones.


_MIX_GT_CODES = np.array([1, 2, 3])  # Uniflow GT codes: hom-ref, het, hom-alt


def _allele_counts(adata, sites=None, min_depth=1):
    """Per-cell (alt, total) read counts and site names.

    SNVs: ALT = pooled major non-reference base (`pseudobulk_major_nonref`),
    total = REF + ALT reads from the `AD_<base>` layers (other bases are ignored).
    Indels: ALT = `AD` (reads carrying the event), total = `AD + REF`.
    """
    var = adata.var if sites is None else adata.var.loc[list(sites)]
    names = list(var.index)
    cols = [adata.var_names.get_loc(s) for s in names]
    def layer(name):
        x = adata.layers[name][:, cols]
        return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)
    n, m = adata.n_obs, len(names)
    if {"AD", "REF"} <= set(adata.layers.keys()):
        alt = layer("AD"); ref = layer("REF")
    else:
        missing = [c for c in ("ref_base", "pseudobulk_major_nonref") if c not in var.columns]
        missing += [f"AD_{b}" for b in "ACGT" if f"AD_{b}" not in adata.layers]
        if missing:
            raise KeyError(f"Read-level allele counts need {missing}; not found in the variant modality.")
        ref_base = var["ref_base"].astype(str).str.upper().to_numpy()
        alt_base = var["pseudobulk_major_nonref"].astype(str).str.upper().to_numpy()
        lay = {b: layer(f"AD_{b}") for b in "ACGT"}
        ref = np.zeros((n, m)); alt = np.zeros((n, m))
        for j in range(m):
            if ref_base[j] in lay:
                ref[:, j] = lay[ref_base[j]][:, j]
            if alt_base[j] in lay and alt_base[j] != ref_base[j]:
                alt[:, j] = lay[alt_base[j]][:, j]
    tot = ref + alt
    tot[tot < min_depth] = 0
    alt[tot == 0] = 0
    return alt, tot, names


def _bb(alt, tot, theta, s):
    """Beta-binomial log pmf without the binomial coefficient (constant across models)."""
    a = theta * s; b = (1.0 - theta) * s
    out = betaln(alt + a, tot - alt + b) - betaln(a, b)
    return np.where(tot > 0, out, 0.0)


class _MixtureModel:
    def __init__(self, alt, tot, rho=0.091, ado_init=0.01, ado_bounds=(0.002, 0.40), rho_max=0.6):
        self.alt, self.tot = alt, tot
        self.s = (1.0 - rho) / rho
        self.ado_bounds = ado_bounds
        self.rho, self.rho_max = rho, rho_max
        self.rho_het = np.full(alt.shape[1], rho)
        self.ado_init = ado_init
        frac = np.divide(alt, tot, out=np.full_like(alt, np.nan), where=tot > 0)
        lo = (frac < 0.15) & (tot >= 5); hi = (frac > 0.85) & (tot >= 5)
        self.eps_lo = np.clip((np.where(lo, alt, 0).sum(0) + 1) / (np.where(lo, tot, 0).sum(0) + 1e3), 1e-4, 0.05)
        self.eps_hi = np.clip((np.where(hi, tot - alt, 0).sum(0) + 1) / (np.where(hi, tot, 0).sum(0) + 1e3), 1e-4, 0.05)
        self.L_ref = _bb(alt, tot, self.eps_lo[None, :], self.s)
        self.L_hom = _bb(alt, tot, 1 - self.eps_hi[None, :], self.s)
        self.L_half = _bb(alt, tot, 0.5, self.s)
        self.ado = np.full(alt.shape[1], ado_init)
        self.ado_global = ado_init
        self.ado_prior_cells = 200
        self._update_het()

    def _update_het(self):
        a = self.ado[None, :]
        self.L_het = np.logaddexp(np.log1p(-a) + self.L_half,
                                  np.log(a / 2) + np.logaddexp(self.L_ref, self.L_hom))
        self.L = np.stack([self.L_ref, self.L_het, self.L_hom], axis=-1)  # n x m x 3

    def estimate_ado(self, G, z, min_cells=50):
        """Per-site dropout and het overdispersion, estimated from cells in het clusters.

        ADO is taken from the *symmetric* part of the hom-looking cells,
        2 * min(ref-like, alt-like): allelic dropout loses either allele, whereas an
        unsplit clone (LOH, subclonal genotype) shifts cells in one direction only.
        Het overdispersion rho_j is a trimmed method-of-moments estimate on cells
        with 0.05 < VAF < 0.95, so one-sided subclones do not inflate it.
        """
        frac = np.divide(self.alt, self.tot, out=np.full_like(self.alt, np.nan), where=self.tot > 0)
        m = self.alt.shape[1]
        raw = np.full(m, np.nan); n_het = np.zeros(m)
        for j in range(m):
            het_cells = np.isin(z, np.flatnonzero(G[:, j] == 1)) & (self.tot[:, j] >= 6)
            n_het[j] = het_cells.sum()
            if n_het[j] < 10:
                continue
            Lr, Lh, Lm = self.L_ref[het_cells, j], self.L_half[het_cells, j], self.L_hom[het_cells, j]
            f_ref = np.mean((Lr - np.maximum(Lh, Lm)) > np.log(20))
            f_alt = np.mean((Lm - np.maximum(Lh, Lr)) > np.log(20))
            raw[j] = 2 * min(f_ref, f_alt)
            mid = het_cells & (self.tot[:, j] >= 10) & (frac[:, j] > 0.05) & (frac[:, j] < 0.95)
            if mid.sum() >= min_cells:
                f_ = frac[mid, j]; n_ = self.tot[mid, j]
                v_bin = np.mean(0.25 / n_); v_obs = np.var(f_)
                rho_j = (v_obs - v_bin) / (0.25 * np.mean(1 - 1 / n_))
                self.rho_het[j] = float(np.clip(rho_j, self.rho, self.rho_max))
        # dropout is largely a library property: pool well-populated sites into a global
        # estimate and shrink each site toward it (pseudo-count `ado_prior_cells`)
        good = np.isfinite(raw) & (n_het >= min_cells)
        if good.any():
            self.ado_global = float(np.clip(np.median(raw[good]), *self.ado_bounds))
        n0 = self.ado_prior_cells
        r_ = np.where(np.isfinite(raw), raw, self.ado_global); nn = np.where(np.isfinite(raw), n_het, 0)
        self.ado = np.clip((nn * r_ + n0 * self.ado_global) / (nn + n0), *self.ado_bounds)
        s_j = (1.0 - self.rho_het) / self.rho_het
        self.L_half = _bb(self.alt, self.tot, 0.5, s_j[None, :])
        self._update_het()

    def cluster_ll(self, G):
        """n x K log-likelihood of each cell under each cluster genotype vector (G: K x m, 0/1/2)."""
        m = G.shape[1]
        return np.stack([self.L[:, np.arange(m), G[k]].sum(1) for k in range(G.shape[0])], axis=1)

    def doublet_ll(self, G, pairs):
        out = np.empty((self.alt.shape[0], len(pairs)))
        th = np.stack([self.eps_lo, np.full_like(self.eps_lo, 0.5), 1 - self.eps_hi])  # 3 x m
        for p, (a, b) in enumerate(pairs):
            theta = 0.5 * (th[G[a], np.arange(G.shape[1])] + th[G[b], np.arange(G.shape[1])])
            out[:, p] = _bb(self.alt, self.tot, theta[None, :], self.s).sum(1)
        return out

    def em(self, G, w, n_iter=8, fixed_new=None):
        """Hard-genotype EM: E-step responsibilities, M-step weights + per-cluster genotype argmax."""
        for _ in range(n_iter):
            ll = self.cluster_ll(G) + np.log(w)[None, :]
            lse = logsumexp(ll, axis=1, keepdims=True)
            r = np.exp(ll - lse)
            w = np.clip(r.mean(0), 1e-8, None); w /= w.sum()
            G_new = np.argmax(np.einsum("nk,nmg->kmg", r, self.L), axis=-1)
            if np.array_equal(G_new, G):
                break
            G = G_new
        ll = self.cluster_ll(G) + np.log(w)[None, :]
        lse = logsumexp(ll, axis=1, keepdims=True)
        r = np.exp(ll - lse)
        self.last_entropy = float(-(r * np.where(r > 0, np.log(np.clip(r, 1e-300, None)), 0)).sum())
        return G, w, float(lse.sum()), ll


def _select_sites(alt, tot, min_cells=10, min_depth=6, rho=0.091):
    """Absolute-count screen: sites where >= min_cells cells support a non-majority genotype."""
    mdl = _MixtureModel(alt, tot, rho=rho)
    cov = tot >= min_depth
    gmap = np.argmax(mdl.L, axis=-1)
    conf = (np.sort(mdl.L, axis=-1)[..., -1] - np.sort(mdl.L, axis=-1)[..., -2]) > np.log(100)
    keep = []
    for j in range(alt.shape[1]):
        ok = cov[:, j] & conf[:, j]
        if ok.sum() < 2 * min_cells:
            keep.append(False); continue
        counts = np.bincount(gmap[ok, j], minlength=3)
        keep.append(counts.sum() - counts.max() >= min_cells)
    return np.array(keep)


def _cluster_mixture_adata(adata, sites=None, screen=None, min_cluster_cells=15, max_clusters=20, n_refine=3, max_tries=25, candidate_llr=1.0,
                              doublet_rate=0.03, min_posterior=0.9, criterion="icl", detect_doublet_clusters=True, min_covered_sites=2,
                              rho=0.091, min_depth=6, return_details=False, verbose=False):
    t0 = time.time()
    if screen is None:
        screen = sites is None
    alt, tot, names = _allele_counts(adata, sites)
    if screen:
        keep = _select_sites(alt, tot, min_cells=min_cluster_cells, min_depth=min_depth, rho=rho)
        alt, tot, names = alt[:, keep], tot[:, keep], [nm for nm, k in zip(names, keep) if k]
    n, m = alt.shape
    if m == 0:
        ## No site separates any group of >= min_cluster_cells cells: one genotype group.
        out = pd.Series("G1", index=adata.obs_names, name="genotype", dtype=object)
        if not return_details:
            return out
        return out, dict(n_clusters=1, cluster_genotypes=pd.DataFrame(index=["G1"]), split_history=pd.DataFrame(),
                         sites=[], ado=pd.Series(dtype=float), rho_het=pd.Series(dtype=float), eps_lo=pd.Series(dtype=float),
                         weights=pd.Series([1.0], index=["G1"]), n_doublet_clusters=0,
                         posterior_max=pd.Series(1.0, index=adata.obs_names), runtime_s=time.time() - t0)
    mdl = _MixtureModel(alt, tot, rho=rho)
    G = np.argmax(mdl.L.sum(0), axis=-1)[None, :]
    w = np.array([1.0])
    G, w, ll_cur, ll_mat = mdl.em(G, w)
    mdl.estimate_ado(G, np.zeros(n, int)); G, w, ll_cur, ll_mat = mdl.em(G, w)
    ent_cur = mdl.last_entropy
    n_par = lambda K: K * m + (K - 1)
    def score(ll, K, ent):
        base = -2 * ll + n_par(K) * np.log(n)
        return base + 2 * ent if criterion == "icl" else base
    tree = [dict(cluster=0, parent=None, site=None, genotype=None, delta_score=None)]
    while G.shape[0] < max_clusters:
        z = np.argmax(ll_mat, axis=1)
        cands = []
        for k in range(G.shape[0]):
            idx = np.flatnonzero(z == k)
            if len(idx) < 2 * min_cluster_cells:
                continue
            Lk = mdl.L[idx]  # nk x m x 3
            for j in range(m):
                a = Lk[:, j, G[k, j]]
                for g in range(3):
                    if g == G[k, j]:
                        continue
                    b = Lk[:, j, g]
                    if np.sum(b - a > candidate_llr) < min_cluster_cells:
                        continue
                    wn = 0.05
                    for _ in range(30):
                        num = np.log(wn) + b; den = np.logaddexp(num, np.log1p(-wn) + a)
                        wn = float(np.clip(np.exp(num - den).mean(), 1e-6, 1 - 1e-6))
                    gain = float(np.logaddexp(np.log(wn) + b, np.log1p(-wn) + a).sum() - a.sum()) + len(idx) * 0  # local
                    # global weight cost: new cluster takes wn of cluster k's mass -> already in local mixture
                    cands.append((gain, k, j, g, wn * len(idx)))
        if not cands:
            break
        cands.sort(key=lambda c: -c[0])
        best = None
        n_valid = 0
        for gain, k, j, g, n_new in cands[:max_tries]:
            if n_valid >= n_refine:
                break
            Gc = np.vstack([G, G[k]]); Gc[-1, j] = g
            wc = np.append(w, w[k] * n_new / max(1, np.sum(z == k)))
            wc[k] -= wc[-1]; wc = np.clip(wc, 1e-6, None); wc /= wc.sum()
            Gc, wc, llc, llm = mdl.em(Gc, wc)
            entc = mdl.last_entropy
            zc = np.argmax(llm, axis=1); sizes = np.bincount(zc, minlength=Gc.shape[0])
            if sizes.min() < min_cluster_cells or len(np.unique(Gc, axis=0)) < Gc.shape[0]:
                continue
            n_valid += 1
            d = score(llc, Gc.shape[0], entc) - score(ll_cur, G.shape[0], ent_cur)
            if d < 0 and (best is None or d < best[0]):
                best = (d, k, j, g, Gc, wc, llc, llm)
        if best is None:
            break
        d, k, j, g, G, w, ll_cur, ll_mat = best
        mdl.estimate_ado(G, np.argmax(ll_mat, axis=1)); G, w, ll_cur, ll_mat = mdl.em(G, w)
        ent_cur = mdl.last_entropy
        tree.append(dict(cluster=G.shape[0] - 1, parent=int(k), site=names[j], genotype=int(_MIX_GT_CODES[g]), delta_score=float(d)))
        if verbose:
            print(f"split C{k} at {names[j]} -> GT {_MIX_GT_CODES[g]}  dScore={d:.0f}  K={G.shape[0]}")
    # doublet-signature clusters: genotype == doublet call of two larger clusters
    # (same genotype where parents agree, het where they differ); under infinite
    # sites a real clone cannot carry this pattern, so the cluster is dropped and
    # its cells are re-assigned to singlet / explicit doublet components below.
    sizes = np.bincount(np.argmax(ll_mat, axis=1), minlength=G.shape[0])
    doublet_clusters = []
    if detect_doublet_clusters and G.shape[0] >= 3:
        for c in np.argsort(sizes):
            others = [k for k in range(G.shape[0]) if k != c and sizes[k] > sizes[c] and k not in doublet_clusters]
            hit = None
            for ia, a in enumerate(others):
                for b in others[ia + 1:]:
                    dc = np.where(G[a] == G[b], G[a], 1)
                    if np.array_equal(dc, G[c]) and not np.array_equal(G[c], G[a]) and not np.array_equal(G[c], G[b]):
                        hit = (a, b); break
                if hit: break
            if hit:
                doublet_clusters.append(int(c))
                tree.append(dict(cluster=int(c), parent=None, site="doublet_of", genotype=None, delta_score=None,
                                 doublet_of=(int(hit[0]), int(hit[1]))))
        if doublet_clusters:
            keep_k = [k for k in range(G.shape[0]) if k not in doublet_clusters]
            remap = {old: new for new, old in enumerate(keep_k)}
            G = G[keep_k]; w = w[keep_k] / w[keep_k].sum()
            for t in tree:
                for f in ("cluster", "parent"):
                    if t.get(f) is not None:
                        t[f] = remap.get(t[f], -1 - t[f])  # dropped clusters -> negative id
                if "doublet_of" in t:
                    t["doublet_of"] = tuple(remap.get(x, x) for x in t["doublet_of"])
    # final assignment with doublet components
    K = G.shape[0]
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K) if np.any(G[a] != G[b])]
    ll_s = mdl.cluster_ll(G) + np.log(w * (1 - doublet_rate))[None, :]
    if pairs:
        pw = np.array([w[a] * w[b] for a, b in pairs]); pw = doublet_rate * pw / pw.sum()
        ll_d = mdl.doublet_ll(G, pairs) + np.log(pw)[None, :]
        ll_all = np.hstack([ll_s, ll_d])
    else:
        ll_all = ll_s
    post = np.exp(ll_all - logsumexp(ll_all, axis=1, keepdims=True))
    best_c = np.argmax(post, axis=1)
    p_single = post[:, :K]
    covered = (tot >= min_depth).sum(1)
    labels = np.empty(n, dtype=object)
    order = np.argsort(-np.bincount(best_c[best_c < K], minlength=K))
    rename = {int(k): f"G{r + 1}" for r, k in enumerate(order)}
    for i in range(n):
        if covered[i] < min(min_covered_sites, m):
            labels[i] = "undetermined"
        elif best_c[i] >= K:
            labels[i] = "doublet" if post[i, best_c[i]] >= min_posterior else "undetermined"
        elif p_single[i, best_c[i]] >= min_posterior:
            labels[i] = rename[int(best_c[i])]
        else:
            labels[i] = "undetermined"
    out = pd.Series(labels, index=adata.obs_names, name="genotype")
    if not return_details:
        return out
    geno = pd.DataFrame(_MIX_GT_CODES[G], index=[rename[k] for k in range(K)], columns=names).loc[[f"G{r + 1}" for r in range(K)]]
    tr = pd.DataFrame(tree)
    nm_ = lambda p: (rename.get(int(p), f"doublet_cluster_{-int(p) - 1}") if p is not None and p == p else None)
    tr["cluster"] = tr["cluster"].map(nm_); tr["parent"] = tr["parent"].map(nm_)
    if "doublet_of" in tr:
        tr["doublet_of"] = tr["doublet_of"].map(lambda d: tuple(rename.get(x) for x in d) if isinstance(d, tuple) else None)
    return out, dict(n_clusters=K, cluster_genotypes=geno, split_history=tr, sites=names, ado=pd.Series(mdl.ado, index=names), rho_het=pd.Series(mdl.rho_het, index=names),
                     eps_lo=pd.Series(mdl.eps_lo, index=names), weights=pd.Series(w, index=[rename[k] for k in range(K)]), n_doublet_clusters=len(doublet_clusters),
                     posterior_max=pd.Series(post.max(1), index=adata.obs_names), runtime_s=time.time() - t0)


def clone_tree_from_genotypes(cluster_genotypes: pd.DataFrame, weights: pd.Series | None = None, root: str | None = None):
    """Minimum-spanning clone tree on genotype-code distance (Prim), rooted at `root`.

    Default root: the cluster closest to the cell-weighted site-wise modal genotype
    (in a tumour sample this is normal tissue / germline). Each edge lists the sites
    whose genotype changes (mutations and LOH events), parent -> child.
    """
    G = cluster_genotypes.to_numpy()
    names = list(cluster_genotypes.index)
    w = np.ones(len(names)) if weights is None else weights.reindex(names).to_numpy()
    if root is None:
        mode = np.array([np.bincount(G[:, j], weights=w, minlength=4).argmax() for j in range(G.shape[1])])
        root = names[int(np.argmin((G != mode).sum(1)))]
    D = np.abs(G[:, None, :] - G[None, :, :]).sum(-1)
    in_tree = [names.index(root)]; edges = []
    while len(in_tree) < len(names):
        best = None
        for a in in_tree:
            for b in range(len(names)):
                if b in in_tree:
                    continue
                if best is None or D[a, b] < best[0]:
                    best = (D[a, b], a, b)
        _, a, b = best; in_tree.append(b)
        changed = [f"{c}:{G[a, j]}>{G[b, j]}" for j, c in enumerate(cluster_genotypes.columns) if G[a, j] != G[b, j]]
        edges.append(dict(parent=names[a], child=names[b], n_changes=len(changed), changes=";".join(changed)))
    return pd.DataFrame(edges)



def cluster_genotypes_mixture(
    mdata: md.MuData,
    modality: str = "snv",
    features: list[str] | None = None,
    min_cluster_cells: int = 15,
    max_clusters: int = 20,
    criterion: str = "icl",
    doublet_rate: float = 0.05,
    min_posterior: float = 0.9,
    min_depth: int = 11,
    min_covered_sites: int = 2,
    return_details: bool = False,
    verbose: bool = False,
) -> pd.Series | tuple[pd.Series, dict]:
    """Cluster cells into genotype groups with a read-level beta-binomial mixture.

    Works for donor mixtures (groups differing at many germline sites) and for
    clonal samples such as tumour subclones (groups differing at one or a few
    sites). Groups are discovered one genotype change at a time; doublets
    between groups are labelled `doublet`. See the "Genotype clustering"
    section comment in this module for the model.

    Args:
        mdata: MuData object with a variant modality, subset to cells.
        modality: `"snv"` (uses `AD_<base>` layers, `ref_base`,
            `pseudobulk_major_nonref`) or `"indel"` (uses `AD` and `REF`).
        features: Sites to use. If `None`, sites are screened by an absolute
            count of cells supporting a non-majority genotype.
        min_cluster_cells: Smallest clone (cells) that may be reported; also
            the support required by the feature screen.
        max_clusters: Upper bound on the number of clusters.
        criterion: `"icl"` (default) or `"bic"` for accepting splits.
        doublet_rate: Prior fraction of heterotypic doublets.
        min_posterior: Minimum posterior for a `G*` or `doublet` label.
        min_depth: Minimum REF + ALT reads for a site to count as covered.
        min_covered_sites: Minimum covered informative sites per cell.
        return_details: Whether to also return diagnostics.
        verbose: Print each accepted split.

    Returns:
        Barcode-indexed labels (`G1`, `G2`, ..., `doublet`, `undetermined`)
        and, if requested, a dict with `n_clusters`, `cluster_genotypes`
        (clusters x sites, Uniflow GT codes 1/2/3), `weights`, `sites`, `ado`,
        `rho_het`, `eps_lo`, `posterior_max`, `split_history`,
        `n_doublet_clusters` and `runtime_s`.

    Raises:
        KeyError: If the modality or its read-count layers are missing.
        ValueError: If parameters are invalid.
    """
    _require_modality(mdata, modality)
    screen = features is None
    if criterion not in ("icl", "bic"):
        raise ValueError("`criterion` must be 'icl' or 'bic'.")
    if min_cluster_cells < 2:
        raise ValueError("`min_cluster_cells` must be at least 2.")
    if not 0 <= doublet_rate < 1:
        raise ValueError("`doublet_rate` must be in [0, 1).")
    if not 0 < min_posterior <= 1:
        raise ValueError("`min_posterior` must be in (0, 1].")
    adata = mdata.mod[modality]
    if features is not None:
        unknown = [f for f in features if f not in adata.var_names]
        if unknown:
            raise KeyError(f"Unknown {modality!r} features: {unknown[:5]}")
    elif "is_measured" in adata.var.columns:
        measured = adata.var["is_measured"].fillna(False).astype(bool)
        if not measured.all():
            features = list(adata.var_names[measured.to_numpy()])
    return _cluster_mixture_adata(
        adata, sites=features, screen=screen, min_cluster_cells=min_cluster_cells, max_clusters=max_clusters,
        criterion=criterion, doublet_rate=doublet_rate, min_posterior=min_posterior,
        min_depth=min_depth, min_covered_sites=min_covered_sites,
        return_details=return_details, verbose=verbose,
    )


## -----------------------------------------------------------------------------
## Single-feature extraction
## -----------------------------------------------------------------------------


def variant_values(
    mdata: md.MuData,
    feature: str,
    modality: str = "snv",
    value: str = "vaf",
    min_depth: int = 10,
    min_gq: float | None = DEFAULT_MIN_GQ,
    layer: str | None = None,
) -> pd.Series:
    """Extract per-cell evidence for one SNV site or indel event.

    Observations below `min_depth` are returned as missing rather than zero so
    that lack of coverage is not read as reference evidence. For
    `value="gt"`, not-genotyped entries and genotypes with `GQ < min_gq` are
    also missing.

    Args:
        mdata: MuData object containing variant evidence.
        feature: SNV site or indel event name in `.var_names`.
        modality: Variant modality, either `"snv"` or `"indel"`.
        value: `"vaf"` (`X`), `"gt"` (`hom_ref`/`het`/`hom_alt`), `"gq"`,
            or `"variant_reads"`.
        min_depth: Minimum `DP` required for an evaluable observation.
        min_gq: Minimum genotype quality applied when `value="gt"`.
        layer: Optional layer to use instead of `.X` when `value="vaf"`.

    Returns:
        Barcode-indexed Series containing the requested evidence.

    Raises:
        KeyError: If the modality, feature, or required layer is absent.
        ValueError: If `value`, `modality`, `min_depth` or `min_gq` is invalid.
    """
    _require_modality(mdata, modality)
    _validate_min_gq(min_gq)
    if min_depth < 0:
        raise ValueError("`min_depth` must be non-negative.")

    adata = mdata.mod[modality]
    if feature not in adata.var_names:
        raise KeyError(f"{feature!r} is absent from {modality!r}.var_names.")
    if "DP" not in adata.layers:
        raise KeyError(f"{modality!r}.layers does not contain 'DP'.")

    feature_idx = adata.var_names.get_loc(feature)

    def get_column(matrix) -> np.ndarray:
        return np.asarray(_dense(matrix[:, [feature_idx]])).ravel()

    covered = get_column(adata.layers["DP"]) >= min_depth

    if value == "vaf":
        values = get_column(_get_matrix(adata, layer)).astype(float)
        values[~covered] = np.nan

    elif value == "variant_reads":
        if modality == "indel":
            if "AD" not in adata.layers:
                raise KeyError("'indel'.layers does not contain 'AD'.")
            values = get_column(adata.layers["AD"]).astype(float)
        else:
            if "pseudobulk_major_nonref" not in adata.var.columns:
                raise KeyError("'snv'.var does not contain 'pseudobulk_major_nonref'.")
            base = adata.var.loc[feature, "pseudobulk_major_nonref"]
            if pd.isna(base):
                raise KeyError(f"No pseudobulk major non-reference base for {feature!r}.")
            ad_layer = f"AD_{base}"
            if ad_layer not in adata.layers:
                raise KeyError(f"'snv'.layers does not contain {ad_layer!r}.")
            values = get_column(adata.layers[ad_layer]).astype(float)
        values[~covered] = np.nan

    elif value in ("gt", "gq"):
        gt, gq = _genotype_layers(adata[:, [feature]], modality)
        gt, gq = gt.ravel(), gq.ravel()
        if value == "gq":
            values = gq.astype(float)
            values[(gt == GT_NOT_GENOTYPED) | ~covered] = np.nan
        else:
            keep = _confident(gt, gq, min_gq) & covered
            labels = {GT_HOM_REF: "hom_ref", GT_HET: "het", GT_HOM_ALT: "hom_alt"}
            values = pd.Series(gt).map(labels).to_numpy(dtype=object)
            values[~keep] = pd.NA

    else:
        raise ValueError("`value` must be 'vaf', 'gt', 'gq', or 'variant_reads'.")

    return pd.Series(values, index=adata.obs_names, name=feature)
