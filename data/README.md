<p align="center">
  <img src="../docs/assets/branding/vignettes-docs-header.svg" alt="Uniflow Vignettes" width="100%">
</p>

[← Repository](../README.md) · [Quickstart vignette](../vignettes/00_quickstart.ipynb) · [Example data](README.md) · [Changelog](../CHANGELOG.md) · [Uniflow documentation](https://github.com/Atrandi-Biosciences/uniflow/blob/v0.4.1/README.md)

---

# Example data

The quickstart vignette downloads the curated example dataset to this folder on first run:

```text
data/pbmc_2donor_example.h5mu                     # MuData count object (about 19 MB)
data/pbmc_2donor_example_full_read_DNA.parquet    # per-read DNA table (about 3.4 MB)
```

To download them manually, run from the repository root:

```bash
BASE=https://atrandi-public.s3.eu-north-1.amazonaws.com/public/vignettes/rna_dna_coseq_v0.4.1
curl -L -o data/pbmc_2donor_example.h5mu "$BASE/pbmc_2donor_example.h5mu"
curl -L -o data/pbmc_2donor_example_full_read_DNA.parquet "$BASE/pbmc_2donor_example_full_read_DNA.parquet"
```

Files in this folder other than this README are ignored by git.

## Documentation sections

1. [Repository README](../README.md)
2. [Quickstart vignette](../vignettes/00_quickstart.ipynb)
3. [Example data](README.md)
4. [Changelog](../CHANGELOG.md)
