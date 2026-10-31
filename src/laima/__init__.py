"""Small helpers for loading and exploring single-cell multiomics output.

Compatible with Uniflow >= 0.3 output (validated against v0.4.1).
"""

__version__ = "0.1.0"

from .utility import (
    amplicon_rna_table
    )
from .plots import (
    plot_amplicon_vs_rna,
    plot_knee_curve,
    plot_umap,
    plot_amplicon_counts_by_target,
    plot_amplicon_oncoprint,
)
from .qc import (
    describe,
    add_amplicon_qc,
    summarize_amplicon_qc
) 

from .experimental_plots import(
    plot_variant_filter_diagnostics,
    plot_variant_lollipop,
    plot_snv_allele_heatmap,
)

from .experimental_gt import(
    summarize_variant_qc,
    variant_values,
    filter_variant_features,
    pipeline_genotype_table,
    snv_allele_ratio_table,
    cluster_genotypes_mixture,
    clone_tree_from_genotypes,
)

__all__ = [
    "amplicon_rna_table",
    "describe",
    "add_amplicon_qc",
    "summarize_amplicon_qc",
    "plot_amplicon_vs_rna",
    "plot_knee_curve",
    "plot_umap",
    "plot_amplicon_counts_by_target",
    "plot_amplicon_oncoprint",
    "variant_values",
    "snv_allele_ratio_table",
    "cluster_genotypes_mixture",
    "clone_tree_from_genotypes",
    "summarize_variant_qc",
    "pipeline_genotype_table",
    "filter_variant_features",
    "plot_variant_filter_diagnostics",
    "plot_variant_lollipop",
    "plot_snv_allele_heatmap",
]
