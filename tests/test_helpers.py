"""Tests for the stable customer-facing helpers in :mod:`laima`.

The unit tests use small synthetic MuData objects so the default test suite is
fast and does not depend on the example dataset. Synthetic variant modalities
follow the Uniflow >= 0.3 genotype schema (dense ``GT`` with -1/1/2/3, ``GQ``
NaN where ``GT`` is -1).

Opt-in integration checks:

- ``LAIMA_RUN_INTEGRATION=1`` validates ``data/pbmc_2donor_example.h5mu`` and
  ``data/pbmc_2donor_example_full_read_DNA.parquet``.
- ``LAIMA_VARIANT_H5MU=/path/to/counts.h5mu`` validates the variant
  schema of a Uniflow output processed with variant calling and runs the
  genotype helpers on it.
"""

from __future__ import annotations

import os
from pathlib import Path

import mudata as md
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from mudata import MuData
from plotnine import ggplot
from scipy import sparse

import laima


@pytest.fixture
def synthetic_mdata() -> MuData:
    """Return a small two-modality object representative of the vignette."""
    barcodes = pd.Index(["cell_1", "cell_2", "cell_3", "cell_4"], name="barcode")

    rna = AnnData(
        X=sparse.csr_matrix(
            [
                [10, 0, 1],
                [5, 2, 0],
                [0, 4, 2],
                [1, 1, 1],
            ],
            dtype=np.int32,
        ),
        obs=pd.DataFrame(
            {
                "is_cell": [True, True, True, False],
                "rna_label": ["A", "A", "B", "B"],
                "rna_numeric": [1.0, 2.0, 3.0, 4.0],
            },
            index=barcodes,
        ),
        var=pd.DataFrame(index=["GENE1", "GENE2", "GENE3"]),
    )
    rna.obsm["X_umap"] = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.5],
            [0.5, 1.5],
            [1.5, 1.0],
        ],
        dtype=float,
    )

    amp = AnnData(
        X=sparse.csr_matrix(
            [
                [100, 10],
                [80, 0],
                [20, 40],
                [0, 5],
            ],
            dtype=np.int32,
        ),
        obs=pd.DataFrame(
            {
                "amp_label": ["high", "high", "mid", "low"],
                "amp_numeric": [100.0, 80.0, 60.0, 5.0],
            },
            index=barcodes,
        ),
        var=pd.DataFrame(index=["AMP1", "AMP2"]),
    )

    mdata = MuData({"gene_expression": rna, "amplicon": amp})
    mdata.obs["batch"] = pd.Categorical(["batch_1", "batch_1", "batch_2", "batch_2"])
    mdata.obs["priority_meta"] = ["global_1", "global_2", "global_3", "global_4"]

    # Add the same-named metadata to modalities so source priority can be tested.
    mdata.mod["gene_expression"].obs["priority_meta"] = [
        "rna_1",
        "rna_2",
        "rna_3",
        "rna_4",
    ]
    mdata.mod["amplicon"].obs["priority_meta"] = [
        "amp_1",
        "amp_2",
        "amp_3",
        "amp_4",
    ]

    return mdata


@pytest.fixture
def partially_overlapping_mdata() -> MuData:
    """Return RNA/amplicon modalities with different barcode sets and order."""
    rna = AnnData(
        X=sparse.csr_matrix([[1, 1], [0, 3], [2, 2]], dtype=np.int32),
        obs=pd.DataFrame(
            {"rna_meta": ["r1", "r2", "r3"]},
            index=["cell_1", "cell_2", "cell_3"],
        ),
        var=pd.DataFrame(index=["GENE1", "GENE2"]),
    )
    amp = AnnData(
        X=sparse.csr_matrix([[5, 0], [2, 1], [9, 1]], dtype=np.int32),
        obs=pd.DataFrame(
            {"amp_meta": ["a3", "a1", "a4"]},
            index=["cell_3", "cell_1", "cell_4"],
        ),
        var=pd.DataFrame(index=["AMP1", "AMP2"]),
    )
    return MuData({"gene_expression": rna, "amplicon": amp})


# -----------------------------------------------------------------------------
# Public API contract
# -----------------------------------------------------------------------------


def test_public_api_exports_existing_unique_names() -> None:
    """Every advertised top-level symbol should exist exactly once in __all__."""
    assert len(laima.__all__) == len(set(laima.__all__)), "Duplicate names found in laima.__all__."

    missing = [name for name in laima.__all__ if not hasattr(laima, name)]
    assert not missing, f"laima.__all__ contains missing exports: {missing}"


# -----------------------------------------------------------------------------
# qc.py
# -----------------------------------------------------------------------------


def test_describe_reports_expected_modalities(synthetic_mdata: MuData) -> None:
    summary = laima.describe(synthetic_mdata).set_index("modality")

    assert set(summary.index) == {"gene_expression", "amplicon"}
    assert summary.loc["gene_expression", "n_cells"] == 4
    assert summary.loc["gene_expression", "n_features"] == 3
    assert summary.loc["gene_expression", "feature_type"] == "gene"
    assert summary.loc["amplicon", "feature_type"] == "amplicon"
    assert summary.loc["amplicon", "layers"] == "(X only)"


def test_describe_retains_unknown_modalities() -> None:
    protein = AnnData(
        X=np.ones((2, 1), dtype=np.int32),
        obs=pd.DataFrame(index=["cell_1", "cell_2"]),
        var=pd.DataFrame(index=["PROTEIN1"]),
    )
    summary = laima.describe(MuData({"protein": protein}))

    assert summary.loc[0, "modality"] == "protein"
    assert summary.loc[0, "feature_type"] == "unknown"
    assert summary.loc[0, "description"] == "Unrecognized modality."


@pytest.mark.parametrize("use_sparse", [False, True])
def test_add_amplicon_qc_adds_total_and_target_counts(
    synthetic_mdata: MuData,
    use_sparse: bool,
) -> None:
    amp = synthetic_mdata.mod["amplicon"]
    dense = np.asarray(amp.X.toarray())
    amp.X = sparse.csr_matrix(dense) if use_sparse else dense.copy()

    laima.add_amplicon_qc(synthetic_mdata)

    np.testing.assert_array_equal(amp.obs["total_counts"].to_numpy(), [110, 80, 60, 5])
    np.testing.assert_array_equal(amp.obs["counts_AMP1"].to_numpy(), [100, 80, 20, 0])
    np.testing.assert_array_equal(amp.obs["counts_AMP2"].to_numpy(), [10, 0, 40, 5])


def test_add_amplicon_qc_supports_custom_column_names(synthetic_mdata: MuData) -> None:
    laima.add_amplicon_qc(
        synthetic_mdata,
        total_col="amplicon_reads",
        target_prefix="target_",
    )

    obs = synthetic_mdata.mod["amplicon"].obs
    assert "amplicon_reads" in obs
    assert "target_AMP1" in obs
    assert "target_AMP2" in obs


def test_add_amplicon_qc_raises_for_missing_modality(synthetic_mdata: MuData) -> None:
    with pytest.raises(KeyError, match="missing"):
        laima.add_amplicon_qc(synthetic_mdata, amplicon_mod="missing")


def test_summarize_amplicon_qc_calculates_expected_statistics(
    synthetic_mdata: MuData,
) -> None:
    summary = laima.summarize_amplicon_qc(synthetic_mdata).set_index("target")

    amp1 = np.array([100.0, 80.0, 20.0, 0.0])
    q1, median, q3 = np.percentile(amp1, [25, 50, 75])
    mad = np.median(np.abs(amp1 - median))

    assert summary.loc["AMP1", "n_cells"] == 4
    assert summary.loc["AMP1", "min"] == 0
    assert summary.loc["AMP1", "max"] == 100
    assert summary.loc["AMP1", "q1"] == pytest.approx(q1)
    assert summary.loc["AMP1", "median"] == pytest.approx(median)
    assert summary.loc["AMP1", "q3"] == pytest.approx(q3)
    assert summary.loc["AMP1", "iqr"] == pytest.approx(q3 - q1)
    assert summary.loc["AMP1", "mad"] == pytest.approx(mad)
    assert summary.loc["AMP1", "normalized_iqr"] == pytest.approx((q3 - q1) / median)
    assert summary.loc["AMP1", "robust_cv"] == pytest.approx((1.4826 * mad) / median)


def test_summarize_amplicon_qc_preserves_requested_target_order(
    synthetic_mdata: MuData,
) -> None:
    summary = laima.summarize_amplicon_qc(
        synthetic_mdata,
        targets=["AMP2", "AMP1"],
    )
    assert summary["target"].tolist() == ["AMP2", "AMP1"]


def test_summarize_amplicon_qc_returns_nan_relative_metrics_for_zero_median() -> None:
    amp = AnnData(
        X=sparse.csr_matrix([[0], [0], [0]], dtype=np.int32),
        obs=pd.DataFrame(index=["c1", "c2", "c3"]),
        var=pd.DataFrame(index=["AMP0"]),
    )
    summary = laima.summarize_amplicon_qc(MuData({"amplicon": amp}))

    assert np.isnan(summary.loc[0, "normalized_iqr"])
    assert np.isnan(summary.loc[0, "robust_cv"])


def test_summarize_amplicon_qc_raises_for_unknown_target(synthetic_mdata: MuData) -> None:
    with pytest.raises(KeyError, match="NOT_A_TARGET"):
        laima.summarize_amplicon_qc(synthetic_mdata, targets=["NOT_A_TARGET"])


# -----------------------------------------------------------------------------
# utility.py
# -----------------------------------------------------------------------------


def test_amplicon_rna_table_aligns_shared_barcodes_by_name(
    partially_overlapping_mdata: MuData,
) -> None:
    table = laima.amplicon_rna_table(partially_overlapping_mdata)
    result = table.set_index("barcode")

    assert set(result.index) == {"cell_1", "cell_3"}
    assert result.loc["cell_1", "total_amplicon_counts"] == 3
    assert result.loc["cell_1", "total_rna_counts"] == 2
    assert result.loc["cell_3", "total_amplicon_counts"] == 5
    assert result.loc["cell_3", "total_rna_counts"] == 4


def test_amplicon_rna_table_prefers_global_metadata(synthetic_mdata: MuData) -> None:
    table = laima.amplicon_rna_table(synthetic_mdata, meta_col="priority_meta")

    assert table["priority_meta"].tolist() == [
        "global_1",
        "global_2",
        "global_3",
        "global_4",
    ]


def test_amplicon_rna_table_falls_back_to_modality_metadata(
    partially_overlapping_mdata: MuData,
) -> None:
    rna_table = laima.amplicon_rna_table(partially_overlapping_mdata, meta_col="rna_meta")
    amp_table = laima.amplicon_rna_table(partially_overlapping_mdata, meta_col="amp_meta")

    assert dict(zip(rna_table["barcode"], rna_table["rna_meta"])) == {
        "cell_1": "r1",
        "cell_3": "r3",
    }
    assert dict(zip(amp_table["barcode"], amp_table["amp_meta"])) == {
        "cell_1": "a1",
        "cell_3": "a3",
    }


def test_amplicon_rna_table_applies_thresholds_before_subsampling(
    synthetic_mdata: MuData,
) -> None:
    table = laima.amplicon_rna_table(
        synthetic_mdata,
        min_rna_counts=6,
        min_amp_counts=50,
        max_cells=10,
    )

    # RNA totals: 11, 7, 6, 3; amplicon totals: 110, 80, 60, 5.
    assert set(table["barcode"]) == {"cell_1", "cell_2", "cell_3"}


def test_amplicon_rna_table_subsampling_is_reproducible(synthetic_mdata: MuData) -> None:
    first = laima.amplicon_rna_table(synthetic_mdata, max_cells=2, random_state=17)
    second = laima.amplicon_rna_table(synthetic_mdata, max_cells=2, random_state=17)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 2


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"max_cells": 0}, ValueError, "max_cells"),
        ({"min_rna_counts": -1}, ValueError, "threshold"),
        ({"min_amp_counts": -1}, ValueError, "threshold"),
        ({"meta_col": "does_not_exist"}, KeyError, "does_not_exist"),
        ({"rna_mod": "missing"}, KeyError, "missing"),
    ],
)
def test_amplicon_rna_table_validates_inputs(
    synthetic_mdata: MuData,
    kwargs: dict,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        laima.amplicon_rna_table(synthetic_mdata, **kwargs)


def test_amplicon_rna_table_raises_when_modalities_share_no_barcodes() -> None:
    rna = AnnData(
        X=np.ones((2, 1)),
        obs=pd.DataFrame(index=["r1", "r2"]),
        var=pd.DataFrame(index=["GENE1"]),
    )
    amp = AnnData(
        X=np.ones((2, 1)),
        obs=pd.DataFrame(index=["a1", "a2"]),
        var=pd.DataFrame(index=["AMP1"]),
    )

    with pytest.raises(ValueError, match="share no barcodes"):
        laima.amplicon_rna_table(MuData({"gene_expression": rna, "amplicon": amp}))


# -----------------------------------------------------------------------------
# plots.py -- smoke tests plus input validation
# -----------------------------------------------------------------------------


def test_plot_amplicon_vs_rna_returns_plotnine_object(synthetic_mdata: MuData) -> None:
    plot = laima.plot_amplicon_vs_rna(
        synthetic_mdata,
        meta_col="batch",
        pseudocount=0.5,
        max_cells=4,
    )

    assert isinstance(plot, ggplot)
    assert len(plot.data) == 4
    np.testing.assert_allclose(
        plot.data["_rna"].to_numpy(),
        plot.data["total_rna_counts"].to_numpy() + 0.5,
    )
    np.testing.assert_allclose(
        plot.data["_amp"].to_numpy(),
        plot.data["total_amplicon_counts"].to_numpy() + 0.5,
    )


def test_plot_amplicon_vs_rna_requires_positive_pseudocount(
    synthetic_mdata: MuData,
) -> None:
    with pytest.raises(ValueError, match="pseudocount"):
        laima.plot_amplicon_vs_rna(synthetic_mdata, pseudocount=0)


def test_plot_knee_curve_computes_counts_when_obs_column_is_missing(
    synthetic_mdata: MuData,
) -> None:
    plot = laima.plot_knee_curve(
        synthetic_mdata,
        mod="gene_expression",
        count_col="not_precomputed",
        meta_col="batch",
    )

    assert isinstance(plot, ggplot)
    assert set(plot.data["total_counts"]) == {11.0, 7.0, 6.0, 3.0}
    assert set(plot.data["barcode_rank"]) == {1.0, 2.0, 3.0, 4.0}


def test_plot_knee_curve_validates_inputs(synthetic_mdata: MuData) -> None:
    with pytest.raises(ValueError, match="pseudocount"):
        laima.plot_knee_curve(synthetic_mdata, pseudocount=0)

    with pytest.raises(KeyError, match="missing_meta"):
        laima.plot_knee_curve(synthetic_mdata, meta_col="missing_meta")


def test_plot_umap_uses_coordinates_and_cross_modality_metadata(
    synthetic_mdata: MuData,
) -> None:
    plot = laima.plot_umap(
        synthetic_mdata,
        color_col="amp_numeric",
        split_col="batch",
        shuffle=False,
    )

    assert isinstance(plot, ggplot)
    np.testing.assert_allclose(plot.data["UMAP1"], [0.0, 1.0, 0.5, 1.5])
    np.testing.assert_allclose(plot.data["UMAP2"], [0.0, 0.5, 1.5, 1.0])
    np.testing.assert_allclose(plot.data["amp_numeric"], [100.0, 80.0, 60.0, 5.0])
    assert list(plot.data["batch"].astype(str)) == ["batch_1", "batch_1", "batch_2", "batch_2"]


def test_plot_umap_log1p_transforms_numeric_metadata(synthetic_mdata: MuData) -> None:
    plot = laima.plot_umap(
        synthetic_mdata,
        color_col="rna_numeric",
        log1p_color=True,
        shuffle=False,
    )

    np.testing.assert_allclose(plot.data["rna_numeric"], np.log1p([1.0, 2.0, 3.0, 4.0]))


def test_plot_umap_validates_embedding_and_metadata(synthetic_mdata: MuData) -> None:
    without_umap = synthetic_mdata.copy()
    del without_umap.mod["gene_expression"].obsm["X_umap"]

    with pytest.raises(KeyError, match="X_umap"):
        laima.plot_umap(without_umap)

    with pytest.raises(KeyError, match="missing_color"):
        laima.plot_umap(synthetic_mdata, color_col="missing_color")

    with pytest.raises(TypeError, match="numeric"):
        laima.plot_umap(
            synthetic_mdata,
            color_col="amp_label",
            log1p_color=True,
            shuffle=False,
        )


def test_plot_amplicon_counts_by_target_returns_expected_long_table(
    synthetic_mdata: MuData,
) -> None:
    plot = laima.plot_amplicon_counts_by_target(
        synthetic_mdata,
        targets=["AMP2"],
        pseudocount=0.5,
        max_cells=10,
    )

    assert isinstance(plot, ggplot)
    assert set(plot.data["target"]) == {"AMP2"}
    assert len(plot.data) == 4
    np.testing.assert_allclose(
        plot.data["_reads"].to_numpy(),
        plot.data["reads"].to_numpy() + 0.5,
    )


def test_plot_amplicon_counts_by_target_validates_inputs(synthetic_mdata: MuData) -> None:
    with pytest.raises(ValueError, match="pseudocount"):
        laima.plot_amplicon_counts_by_target(synthetic_mdata, pseudocount=0)

    with pytest.raises(KeyError, match="UNKNOWN"):
        laima.plot_amplicon_counts_by_target(synthetic_mdata, targets=["UNKNOWN"])


def test_plot_amplicon_oncoprint_builds_feature_and_summary_rows(
    synthetic_mdata: MuData,
) -> None:
    plot = laima.plot_amplicon_oncoprint(
        synthetic_mdata,
        detection_threshold=10,
        percent_detected_thresholds=(50, 100),
    )

    assert isinstance(plot, ggplot)
    targets = set(plot.data["target"].dropna().astype(str))
    assert {"AMP1", "AMP2", "ALL_DETECTED", ">=50%_DETECTED", ">=100%_DETECTED"} <= targets
    assert set(plot.data["barcode"]) == {"cell_1", "cell_2", "cell_3", "cell_4"}


def test_plot_amplicon_oncoprint_includes_expression_only_barcodes() -> None:
    rna = AnnData(
        X=np.ones((3, 1)),
        obs=pd.DataFrame(index=["cell_1", "cell_2", "rna_only"]),
        var=pd.DataFrame(index=["GENE1"]),
    )
    amp = AnnData(
        X=np.array([[20], [0]], dtype=np.int32),
        obs=pd.DataFrame(index=["cell_1", "cell_2"]),
        var=pd.DataFrame(index=["AMP1"]),
    )
    plot = laima.plot_amplicon_oncoprint(
        MuData({"gene_expression": rna, "amplicon": amp}),
        detection_threshold=10,
    )

    assert "rna_only" in set(plot.data["barcode"])
    row = plot.data[(plot.data["barcode"] == "rna_only") & (plot.data["target"].astype(str) == "AMP1")]
    assert row["detected"].iloc[0] == 0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"detection_threshold": -1}, "non-negative"),
        ({"detection_threshold": 0, "percent_detected_thresholds": -1}, "between 0 and 100"),
        ({"detection_threshold": 0, "percent_detected_thresholds": 101}, "between 0 and 100"),
    ],
)
def test_plot_amplicon_oncoprint_validates_thresholds(
    synthetic_mdata: MuData,
    kwargs: dict,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        laima.plot_amplicon_oncoprint(synthetic_mdata, **kwargs)


# -----------------------------------------------------------------------------
# experimental_gt.py / experimental_plots.py -- Uniflow >= 0.3 genotype schema
# -----------------------------------------------------------------------------


def _variant_mdata(n_per_group: int = 30) -> MuData:
    """Two genotype groups, 4 SNV sites and 2 indels in the Uniflow >= 0.3 schema."""
    rng = np.random.default_rng(0)
    n = 2 * n_per_group
    barcodes = pd.Index([f"cell_{i}" for i in range(n)])
    group = np.repeat([0, 1], n_per_group)

    ## SNV genotypes: sites 0-2 separate the groups, site 3 is invariant hom-ref.
    gt = np.ones((n, 4), dtype=np.int8)
    gt[group == 0, 0] = 2
    gt[group == 1, 1] = 3
    gt[group == 0, 2] = 2
    gq = np.full((n, 4), 60.0, dtype=np.float32)
    gt[0, 3] = -1           # one not-genotyped entry
    gq[0, 3] = np.nan
    gq[1, 3] = 10.0         # one low-GQ hom-ref call

    dp = np.where(gt == -1, 0, 20).astype(np.int32)
    ref_base = np.array(["C", "A", "G", "T"])
    alt_base = np.array(["T", "G", "A", "C"])
    layers = {f"AD_{b}": np.zeros((n, 4), dtype=np.int32) for b in "ACGTN"}
    alt_frac = np.select([gt == 2, gt == 3], [0.5, 1.0], default=0.0)
    for j in range(4):
        alt_reads = np.rint(dp[:, j] * alt_frac[:, j]).astype(np.int32)
        layers[f"AD_{alt_base[j]}"][:, j] = alt_reads
        layers[f"AD_{ref_base[j]}"][:, j] = dp[:, j] - alt_reads
    nonref = dp - np.stack([layers[f"AD_{ref_base[j]}"][:, j] for j in range(4)], axis=1)
    x = np.divide(nonref, dp, out=np.zeros((n, 4), dtype=np.float32), where=dp > 0)

    snv = AnnData(
        X=sparse.csr_matrix(x),
        obs=pd.DataFrame(index=barcodes),
        var=pd.DataFrame(
            {
                "amplicon_id": pd.Categorical(["ampA", "ampA", "ampB", "ampB"]),
                "amplicon_pos": [10, 20, 30, 40],
                "ref_base": pd.Categorical(ref_base),
                "is_measured": True,
                "is_candidate_variant": [True, True, True, False],
                "n_callers": [4, 3, 2, 1],
                "pseudobulk_depth": 1000.0,
                "pseudobulk_nonref_vaf": np.array([0.25, 0.5, 0.25, 0.001], dtype=np.float32),
                "pseudobulk_major_nonref": pd.Categorical(alt_base),
            },
            index=["ampA_10", "ampA_20", "ampB_30", "ampB_40"],
        ),
    )
    for name, values in layers.items():
        snv.layers[name] = sparse.csr_matrix(values)
    snv.layers["DP"] = sparse.csr_matrix(dp)
    snv.layers["GT"] = gt
    snv.layers["GQ"] = gq

    ## Indels: event 0 carried by group 1 (het); event 1 carried by nobody.
    igt = np.ones((n, 2), dtype=np.int8)
    igt[group == 1, 0] = 2
    igq = np.full((n, 2), 50.0, dtype=np.float32)
    idp = np.full((n, 2), 20, dtype=np.int32)
    iad = np.where(igt == 2, 10, 0).astype(np.int32)
    indel = AnnData(
        X=sparse.csr_matrix(iad / idp),
        obs=pd.DataFrame(index=barcodes),
        var=pd.DataFrame(
            {
                "event_id": ["ampA:del:15:16:-", "ampB:ins:35:36:T"],
                "amplicon_id": pd.Categorical(["ampA", "ampB"]),
                "event_type": pd.Categorical(["del", "ins"]),
                "start_pos": [15, 35],
                "ref_seq": ["CA", "-"],
                "alt_seq": ["-", "T"],
                "n_callers": [3, 1],
                "is_candidate_indel": True,
                "pseudobulk_nonref_vaf": np.array([0.25, 0.001], dtype=np.float32),
                "event_qc_pass": pd.array([True, False], dtype="boolean"),
                "is_measured": True,
            },
            index=["ampA:del:15:16:-", "ampB:ins:35:36:T"],
        ),
    )
    indel.layers["AD"] = sparse.csr_matrix(iad)
    indel.layers["REF"] = sparse.csr_matrix(idp - iad)
    indel.layers["OTHER_INDEL"] = sparse.csr_matrix(np.zeros((n, 2), dtype=np.int32))
    indel.layers["DP"] = sparse.csr_matrix(idp)
    indel.layers["GT"] = igt
    indel.layers["GQ"] = igq

    rna = AnnData(
        X=sparse.csr_matrix(rng.poisson(1.0, size=(n, 3)).astype(np.int32)),
        obs=pd.DataFrame(index=barcodes),
        var=pd.DataFrame(index=["GENE1", "GENE2", "GENE3"]),
    )
    rna.obsm["X_umap"] = rng.normal(size=(n, 2))
    return MuData({"gene_expression": rna, "snv": snv, "indel": indel})


@pytest.fixture
def variant_mdata() -> MuData:
    return _variant_mdata()


def test_summarize_variant_qc_applies_gq_threshold(variant_mdata: MuData) -> None:
    summary = laima.summarize_variant_qc(variant_mdata, candidates_only=False).set_index("feature")

    assert summary.loc["ampA_10", "n_het"] == 30
    assert summary.loc["ampA_10", "n_hom_ref"] == 30
    assert summary.loc["ampA_20", "n_hom_alt"] == 30
    ## Site ampB_40: one not genotyped, one low-GQ call excluded from the confident counts.
    assert summary.loc["ampB_40", "n_not_genotyped"] == 1
    assert summary.loc["ampB_40", "n_low_gq"] == 1
    assert summary.loc["ampB_40", "n_cells_genotyped"] == 58

    relaxed = laima.summarize_variant_qc(variant_mdata, candidates_only=False, min_gq=None)
    assert relaxed.set_index("feature").loc["ampB_40", "n_cells_genotyped"] == 59


def test_summarize_variant_qc_counts_genotyped_indel_non_carriers(variant_mdata: MuData) -> None:
    summary = laima.summarize_variant_qc(variant_mdata, modality="indel").set_index("feature")

    assert summary.loc["ampA:del:15:16:-", "n_hom_ref"] == 30
    assert summary.loc["ampA:del:15:16:-", "n_het"] == 30
    assert summary.loc["ampB:ins:35:36:T", "n_variant_genotype"] == 0
    assert summary.loc["ampA:del:15:16:-", "n_cells_read_supporting_exact"] == 30


def test_candidates_only_drops_non_candidates(variant_mdata: MuData) -> None:
    summary = laima.summarize_variant_qc(variant_mdata, candidates_only=True)
    assert "ampB_40" not in set(summary["feature"])


@pytest.mark.parametrize("legacy", ["zero_code", "sparse"])
def test_legacy_genotype_encoding_is_rejected(variant_mdata: MuData, legacy: str) -> None:
    snv = variant_mdata.mod["snv"]
    gt = np.asarray(snv.layers["GT"]).copy()
    gt[gt == -1] = 0
    snv.layers["GT"] = sparse.csr_matrix(gt) if legacy == "sparse" else gt

    with pytest.raises(ValueError, match="Uniflow < 0.3"):
        laima.summarize_variant_qc(variant_mdata)


def test_missing_variant_modality_raises_informative_error(synthetic_mdata: MuData) -> None:
    with pytest.raises(KeyError, match="variant calling"):
        laima.summarize_variant_qc(synthetic_mdata)


def test_pipeline_genotype_table_masks_not_genotyped_and_low_gq(variant_mdata: MuData) -> None:
    table = laima.pipeline_genotype_table(variant_mdata, candidates_only=False)

    assert table.loc["cell_0", "ampA_10"] == pytest.approx(0.5)
    assert table.loc["cell_59", "ampA_20"] == pytest.approx(1.0)
    assert np.isnan(table.loc["cell_0", "ampB_40"])   # GT -1
    assert np.isnan(table.loc["cell_1", "ampB_40"])   # GQ 10 < 30
    assert table.loc["cell_2", "ampB_40"] == pytest.approx(0.0)
    assert table.attrs["min_gq"] == 30


def test_filter_variant_features_selects_informative_sites(variant_mdata: MuData) -> None:
    snv_hc = laima.filter_variant_features(variant_mdata, modality="snv", min_pseudobulk_vaf=0.1)
    assert list(snv_hc.var_names) == ["ampA_10", "ampA_20", "ampB_30"]

    indel_hc = laima.filter_variant_features(variant_mdata, modality="indel")
    assert list(indel_hc.var_names) == ["ampA:del:15:16:-"]


def test_cluster_genotypes_mixture_recovers_two_groups(variant_mdata: MuData) -> None:
    labels, details = laima.cluster_genotypes_mixture(variant_mdata, min_cluster_cells=10, return_details=True)

    assert details["n_clusters"] == 2
    assert set(details["sites"]) == {"ampA_10", "ampA_20", "ampB_30"}
    first, second = labels.iloc[:30], labels.iloc[30:]
    assert first.nunique() == 1 and second.nunique() == 1
    assert first.iloc[0] != second.iloc[0]


def test_variant_values_gt_respects_depth_and_gq(variant_mdata: MuData) -> None:
    values = laima.variant_values(variant_mdata, feature="ampB_40", value="gt", min_depth=11)
    assert pd.isna(values["cell_0"]) and pd.isna(values["cell_1"])
    assert values["cell_2"] == "hom_ref"

    gq = laima.variant_values(variant_mdata, feature="ampB_40", value="gq", min_depth=0)
    assert np.isnan(gq["cell_0"]) and gq["cell_1"] == pytest.approx(10.0)


def test_snv_allele_ratio_table_uses_dp(variant_mdata: MuData) -> None:
    ratios, ranking = laima.snv_allele_ratio_table(variant_mdata, features=["ampA_10"], min_depth=11)
    assert ratios[("ampA_10", "C")].iloc[0] == pytest.approx(0.5)
    assert set(ranking["site"]) == {"ampA_10"}


def test_experimental_plots_build(variant_mdata: MuData) -> None:
    features = ["ampA_10", "ampA_20", "ampB_30"]
    labels = laima.cluster_genotypes_mixture(variant_mdata, min_cluster_cells=10)

    for plot in (
        laima.plot_variant_filter_diagnostics(variant_mdata, min_pseudobulk_vaf=0.1),
        laima.plot_variant_lollipop(variant_mdata),
        laima.plot_snv_allele_heatmap(variant_mdata, features=features, genotypes=labels, min_depth=11),
    ):
        assert isinstance(plot, ggplot)
        plot.draw()


# -----------------------------------------------------------------------------
# Optional example-data integration checks
# -----------------------------------------------------------------------------


_RUN_INTEGRATION = os.getenv("LAIMA_RUN_INTEGRATION") == "1"
_VARIANT_H5MU = os.getenv("LAIMA_VARIANT_H5MU")


@pytest.mark.skipif(
    not _RUN_INTEGRATION,
    reason="Set LAIMA_RUN_INTEGRATION=1 to validate data/pbmc_2donor_example.h5mu.",
)
def test_example_h5mu_has_expected_customer_schema() -> None:
    """Check the example dataset against the schema assumed by the vignette."""
    repo_root = Path(__file__).resolve().parents[1]
    example = repo_root / "data" / "pbmc_2donor_example.h5mu"
    assert example.exists(), f"Example dataset is missing: {example}"

    mdata = md.read_h5mu(example)
    assert {"gene_expression", "amplicon", "snv", "indel"} <= set(mdata.mod)

    for mod in ("gene_expression", "amplicon"):
        assert {"is_cell", "confidence_score"} <= set(mdata.mod[mod].obs.columns)
        assert mdata.mod[mod].obs["is_cell"].sum() > 0
        ## Uniflow mirrors modality metadata into the global obs with a prefix.
        assert f"{mod}:is_cell" in mdata.obs.columns

    amplicons = list(mdata.mod["amplicon"].var_names)
    assert all(name.startswith("amp") and "_" not in name and "/" not in name for name in amplicons)
    assert "ampIRF4" in amplicons

    for mod in ("snv", "indel"):
        gt = np.asarray(mdata.mod[mod].layers["GT"])
        gq = np.asarray(mdata.mod[mod].layers["GQ"])
        assert set(np.unique(gt)) <= {-1, 1, 2, 3}
        assert np.array_equal(np.isnan(gq), gt == -1)
        assert set(mdata.mod[mod].var["amplicon_id"].astype(str)) <= set(amplicons)


@pytest.mark.skipif(
    not _RUN_INTEGRATION,
    reason="Set LAIMA_RUN_INTEGRATION=1 to validate data/pbmc_2donor_example_full_read_DNA.parquet.",
)
def test_example_read_table_matches_example_h5mu() -> None:
    """Check the example read table against the example MuData object."""
    import polars as pl

    repo_root = Path(__file__).resolve().parents[1]
    reads_path = repo_root / "data" / "pbmc_2donor_example_full_read_DNA.parquet"
    example = repo_root / "data" / "pbmc_2donor_example.h5mu"
    assert reads_path.exists() and example.exists()

    expected_columns = [
        "read_name", "chrom", "start", "end", "flags", "cigar", "mapping_quality",
        "sequence", "quality_scores", "barcode", "barcode_a",
    ]
    reads = pl.scan_parquet(reads_path)
    assert list(reads.collect_schema().names()) == expected_columns

    mdata = md.read_h5mu(example)
    barcodes = reads.select(pl.col("barcode").unique()).collect()["barcode"].to_list()
    assert set(barcodes) <= set(mdata.obs_names)

    amp_cells = mdata.obs_names[mdata.mod["amplicon"].obs["is_cell"].to_numpy(bool)]
    assert set(amp_cells) <= set(barcodes)

    amplicons = reads.select(pl.col("chrom").drop_nulls().unique()).collect()["chrom"].to_list()
    assert set(amplicons) <= set(mdata.mod["amplicon"].var_names)

    per_group = reads.group_by("barcode", "chrom").agg(pl.len().alias("n")).collect()
    assert per_group["n"].max() <= 10

    names = reads.select("read_name").collect()["read_name"]
    assert names.str.contains(r"^read\d{7}$").all() and names.n_unique() == names.len()


@pytest.mark.skipif(
    not _VARIANT_H5MU,
    reason="Set LAIMA_VARIANT_H5MU to a variant-enabled Uniflow counts.h5mu.",
)
def test_variant_h5mu_matches_uniflow_genotype_schema() -> None:
    """Validate a variant-enabled Uniflow output and run the genotype helpers."""
    mdata = md.read_h5mu(_VARIANT_H5MU)
    assert {"snv", "indel"} <= set(mdata.mod)

    assert {"AD_A", "AD_C", "AD_G", "AD_N", "AD_T", "DP", "GT", "GQ"} <= set(mdata.mod["snv"].layers)
    assert {"AD", "REF", "OTHER_INDEL", "DP", "GT", "GQ"} <= set(mdata.mod["indel"].layers)

    for mod in ("snv", "indel"):
        gt = np.asarray(mdata.mod[mod].layers["GT"])
        gq = np.asarray(mdata.mod[mod].layers["GQ"])
        assert set(np.unique(gt)) <= {-1, 1, 2, 3}
        assert np.array_equal(np.isnan(gq), gt == -1)

    cells = mdata.mod["amplicon"].obs["is_cell"].to_numpy(dtype=bool)
    mdata = mdata[cells].copy()
    for mod in ("snv", "indel"):
        summary = laima.summarize_variant_qc(mdata, modality=mod, candidates_only=False)
        assert len(summary) == mdata.mod[mod].n_vars


## -----------------------------------------------------------------------------
## Clonal mixture clustering
## -----------------------------------------------------------------------------


def _clonal_snv_mdata(sizes=(300, 120, 60), n_doublets=0, seed=1) -> MuData:
    """Normal + nested clones on 6 SNV sites, beta-binomial reads, Uniflow >= 0.3 schema.

    Clone A carries sites 0 and 1 (het); clone B (child of A) adds site 2 (het);
    site 3 is a germline het in every cell; sites 4-5 are hom-ref noise sites.
    Optional doublets mix the reads of one Normal and one clone-B cell 1:1.
    """
    rng = np.random.default_rng(seed)
    labels = np.repeat(["Normal", "A", "B"], sizes)
    n, m = len(labels), 6
    geno = np.ones((n, m), dtype=np.int8)
    geno[:, 3] = 2
    geno[np.isin(labels, ["A", "B"]), 0] = 2
    geno[np.isin(labels, ["A", "B"]), 1] = 2
    geno[labels == "B", 2] = 2
    theta = np.select([geno == 2, geno == 3], [0.5, 0.999], default=0.002)
    dp = rng.integers(15, 40, size=(n, m))
    s = (1 - 0.091) / 0.091
    alt = rng.binomial(dp, rng.beta(theta * s, (1 - theta) * s))
    if n_doublets:
        normal, clone_b = np.flatnonzero(labels == "Normal"), np.flatnonzero(labels == "B")
        a = rng.choice(normal, n_doublets, replace=False)
        b = rng.choice(clone_b, n_doublets, replace=True)
        alt = np.vstack([alt, rng.binomial(dp[a], (alt[a] / dp[a] + alt[b] / dp[b]) / 2)])
        dp = np.vstack([dp, dp[a]])
        labels = np.concatenate([labels, ["doublet"] * n_doublets])
        n = len(labels)
    ref_base = np.array(list("CAGTCA")); alt_base = np.array(list("TGACTG"))
    layers = {f"AD_{b}": np.zeros((n, m), dtype=np.int32) for b in "ACGTN"}
    for j in range(m):
        layers[f"AD_{alt_base[j]}"][:, j] = alt[:, j]
        layers[f"AD_{ref_base[j]}"][:, j] = dp[:, j] - alt[:, j]
    snv = AnnData(
        X=sparse.csr_matrix(alt / dp),
        obs=pd.DataFrame({"truth": labels}, index=[f"cell_{i}" for i in range(n)]),
        var=pd.DataFrame(
            {
                "ref_base": pd.Categorical(ref_base),
                "pseudobulk_major_nonref": pd.Categorical(alt_base),
                "is_measured": True,
            },
            index=[f"ampX_{10 * (j + 1)}" for j in range(m)],
        ),
    )
    for name, values in layers.items():
        snv.layers[name] = sparse.csr_matrix(values)
    snv.layers["DP"] = sparse.csr_matrix(dp)
    return MuData({"snv": snv})


def test_cluster_genotypes_mixture_recovers_nested_clones() -> None:
    mdata = _clonal_snv_mdata()
    labels, details = laima.cluster_genotypes_mixture(mdata, return_details=True)
    truth = mdata["snv"].obs["truth"]

    assert details["n_clusters"] == 3
    assert set(details["sites"]) == {"ampX_10", "ampX_20", "ampX_30"}
    ## Assigned cells are pure, each true group maps to its own label, and most cells are assigned.
    assigned = labels.str.startswith("G")
    table = pd.crosstab(truth[assigned], labels[assigned])
    assert (table.max(axis=1) / table.sum(axis=1)).min() >= 0.97
    assert table.idxmax(axis=1).is_unique
    assert (table.max(axis=1) / truth.value_counts().reindex(table.index)).min() >= 0.7
    ## Cluster genotypes reproduce the design at the clone-defining sites.
    smallest = table.idxmax(axis=1)["B"]
    assert details["cluster_genotypes"].loc[smallest, ["ampX_10", "ampX_20", "ampX_30"]].tolist() == [2, 2, 2]


def test_clone_tree_from_genotypes_reconstructs_lineage() -> None:
    mdata = _clonal_snv_mdata()
    labels, details = laima.cluster_genotypes_mixture(mdata, return_details=True)
    mapping = pd.crosstab(labels, mdata["snv"].obs["truth"]).drop(
        ["doublet", "undetermined"], errors="ignore").idxmax(axis=1)
    tree = laima.clone_tree_from_genotypes(details["cluster_genotypes"], details["weights"])
    edges = {(mapping[p], mapping[c]) for p, c in zip(tree["parent"], tree["child"])}
    assert edges == {("Normal", "A"), ("A", "B")}
    assert tree.set_index("child").loc[mapping[mapping == "B"].index[0], "changes"] == "ampX_30:1>2"


def test_cluster_genotypes_mixture_single_group_without_clones() -> None:
    mdata = _clonal_snv_mdata(sizes=(400, 0, 0))
    labels, details = laima.cluster_genotypes_mixture(mdata, return_details=True)
    assert details["n_clusters"] == 1
    assert details["sites"] == []
    assert set(labels) == {"G1"}


def test_cluster_genotypes_mixture_labels_heterotypic_doublets() -> None:
    mdata = _clonal_snv_mdata(sizes=(300, 120, 120), n_doublets=40)
    labels = laima.cluster_genotypes_mixture(mdata, doublet_rate=0.05)
    truth = mdata["snv"].obs["truth"]
    ## Doublets are not confidently assigned to a clone; singlets are rarely called doublets.
    assert labels[truth == "doublet"].isin(["doublet", "undetermined"]).mean() >= 0.85
    assert (labels[truth != "doublet"] == "doublet").mean() <= 0.02


def test_cluster_genotypes_mixture_validates_inputs(variant_mdata: MuData) -> None:
    with pytest.raises(ValueError):
        laima.cluster_genotypes_mixture(variant_mdata, criterion="aic")
    with pytest.raises(KeyError):
        laima.cluster_genotypes_mixture(variant_mdata, features=["not_a_site"])
    with pytest.raises(KeyError):
        laima.cluster_genotypes_mixture(MuData({"gene_expression": variant_mdata["gene_expression"]}))


def test_cluster_genotypes_mixture_runs_on_indels(variant_mdata: MuData) -> None:
    labels = laima.cluster_genotypes_mixture(variant_mdata, modality="indel", min_cluster_cells=10)
    first, second = labels.iloc[:30], labels.iloc[30:]
    assert first.nunique() == 1 and second.nunique() == 1 and first.iloc[0] != second.iloc[0]


@pytest.mark.skipif(
    not _RUN_INTEGRATION,
    reason="Set LAIMA_RUN_INTEGRATION=1 to validate data/pbmc_2donor_example.h5mu.",
)
def test_example_mixture_clustering_finds_two_donors() -> None:
    """The example is a two-donor mixture without subclones: two groups that differ at many germline sites."""
    repo_root = Path(__file__).resolve().parents[1]
    mdata = md.read_h5mu(repo_root / "data" / "pbmc_2donor_example.h5mu")
    cells = mdata["gene_expression"].obs["is_cell"].astype(bool) & mdata["amplicon"].obs["is_cell"].reindex(
        mdata["gene_expression"].obs_names).fillna(False).astype(bool)
    mdata = mdata[cells[cells].index].copy()
    labels, details = laima.cluster_genotypes_mixture(mdata, return_details=True)
    assert details["n_clusters"] == 2
    assert (labels == "undetermined").mean() < 0.01
    assert (labels == "doublet").mean() < 0.05
    cluster_gt = details["cluster_genotypes"]
    assert (cluster_gt.nunique() > 1).sum() >= 10  ## donors differ at about 14 germline SNVs
    ## Assigned cells agree with their own confident genotype calls at a donor-discordant site.
    site = cluster_gt.columns[(cluster_gt.nunique() > 1).to_numpy()][0]
    gt = pd.Series(np.asarray(mdata["snv"][:, site].layers["GT"]).ravel(), index=mdata.obs_names)
    gq = pd.Series(np.asarray(mdata["snv"][:, site].layers["GQ"]).ravel(), index=mdata.obs_names)
    expected = labels.map(cluster_gt[site])
    confident = labels.isin(cluster_gt.index) & (gq >= 30) & (gt > 0)
    assert (gt[confident] == expected[confident]).mean() > 0.95
