# ============================================================
# 01_rna_qc.py
#
# QC pipeline for 3 independent scRNA-seq / snRNA-seq samples.
#
# Performs:
#   1. Data loading
#   2. Gene annotation
#   3. Basic cell/gene QC
#   4. Mitochondrial/ribosomal/HB QC
#   5. Complexity metrics
#   6. Doublet detection with Scrublet
#   7. Replicate-specific QC plots
#   8. Replicate-specific QC thresholds
#   9. Cell filtering
#  10. QC summaries
#  11. Replicate merging
#  12. Post-QC PCA/UMAP diagnostics
#
# IMPORTANT:
# Run on RAW COUNTS, not normalized/log-transformed data.
# ============================================================

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import scrublet as scr
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation


# ============================================================
# 0. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(".")
DATA_DIR = PROJECT_DIR / "data"
QC_DIR = PROJECT_DIR / "qc"

QC_DIR.mkdir(parents=True, exist_ok=True)

# Change these paths to your files.
SAMPLES = {
    "replicate_1": DATA_DIR / "replicate_1" / "filtered_feature_bc_matrix.h5",
    "replicate_2": DATA_DIR / "replicate_2" / "filtered_feature_bc_matrix.h5",
    "replicate_3": DATA_DIR / "replicate_3" / "filtered_feature_bc_matrix.h5",
}

# Choose:
#   "snRNA" = single-nucleus RNA-seq
#   "scRNA" = single-cell RNA-seq
ASSAY = "snRNA"

# Species.
SPECIES = "human"

# Scrublet expected doublet rate.
# 0.05-0.10 is often reasonable, but ideally estimate this
# from the number of cells loaded/recovered on the 10x run.
EXPECTED_DOUBLET_RATE = 0.06


# ------------------------------------------------------------
# Conservative absolute "sanity" thresholds.
#
# These are NOT intended to replace examination of the
# replicate-specific distributions.
# ------------------------------------------------------------

if ASSAY == "snRNA":

    MIN_GENES = 200
    MIN_COUNTS = 500

    # snRNA usually contains relatively little mitochondrial RNA.
    MT_FLOOR = 3.0
    MT_ABSOLUTE_MAX = 15.0

elif ASSAY == "scRNA":

    MIN_GENES = 300
    MIN_COUNTS = 500

    MT_FLOOR = 10.0
    MT_ABSOLUTE_MAX = 30.0

else:
    raise ValueError("ASSAY must be either 'snRNA' or 'scRNA'.")


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================


def mad_limits(values, nmads=5):
    """
    Calculate robust lower and upper limits using median
    +/- n*MAD.

    MAD = median absolute deviation.
    """

    values = np.asarray(values)

    values = values[np.isfinite(values)]

    median = np.median(values)
    mad = median_abs_deviation(values)

    # Handle cases where MAD is zero.
    if mad == 0:
        mad = np.std(values)

    lower = median - nmads * mad
    upper = median + nmads * mad

    return lower, upper


def summarize_sample(adata, sample_name, stage):
    """
    Return one-row QC summary for a sample.
    """

    return pd.DataFrame(
        {
            "sample": [sample_name],
            "stage": [stage],
            "n_cells": [adata.n_obs],
            "n_genes": [adata.n_vars],

            "median_total_counts": [
                np.median(adata.obs["total_counts"])
            ],

            "median_genes_per_cell": [
                np.median(adata.obs["n_genes_by_counts"])
            ],

            "median_pct_mt": [
                np.median(adata.obs["pct_counts_mt"])
            ],

            "median_pct_ribo": [
                np.median(adata.obs["pct_counts_ribo"])
            ],

            "median_doublet_score": [
                np.median(adata.obs["doublet_score"])
                if "doublet_score" in adata.obs
                else np.nan
            ],
        }
    )


# ============================================================
# 2. LOAD ONE SAMPLE
# ============================================================


def load_sample(sample_name, file_path):

    print("\n")
    print("=" * 70)
    print(f"Loading {sample_name}")
    print("=" * 70)

    adata = sc.read_10x_h5(file_path)

    # Ensure unique gene names.
    adata.var_names_make_unique()

    # Add sample information.
    adata.obs["replicate"] = sample_name

    # Make sure matrix is CSR.
    adata.X = adata.X.tocsr()

    print(adata)

    return adata


# ============================================================
# 3. ANNOTATE QC GENE SETS
# ============================================================


def annotate_qc_genes(adata):

    gene_names = adata.var_names.str.upper()

    # Human mitochondrial genes normally start MT-
    adata.var["mt"] = gene_names.str.startswith("MT-")

    # Ribosomal protein genes.
    adata.var["ribo"] = (
        gene_names.str.startswith("RPS")
        |
        gene_names.str.startswith("RPL")
    )

    # Hemoglobin genes.
    # Exclude HBP pseudogene-style prefixes when possible.
    adata.var["hb"] = gene_names.str.match(r"^HB(?!P)")

    return adata


# ============================================================
# 4. CALCULATE QC METRICS
# ============================================================


def calculate_qc(adata):

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo", "hb"],
        percent_top=[20, 50, 100],
        log1p=True,
        inplace=True,
    )

    # Additional useful complexity metric:
    #
    # genes detected / total counts
    #
    # Lower values can indicate unusually low-complexity
    # libraries or high-count cells dominated by few genes.

    adata.obs["genes_per_umi"] = (
        adata.obs["n_genes_by_counts"]
        /
        np.maximum(adata.obs["total_counts"], 1)
    )

    return adata


# ============================================================
# 5. DOUBLETS
# ============================================================


def run_scrublet(adata):

    print("Running Scrublet...")

    scrub = scr.Scrublet(
        adata.X,
        expected_doublet_rate=EXPECTED_DOUBLET_RATE,
        random_state=42,
    )

    doublet_scores, predicted_doublets = scrub.scrub_doublets()

    adata.obs["doublet_score"] = doublet_scores
    adata.obs["predicted_doublet"] = predicted_doublets

    print(
        "Predicted doublet fraction:",
        predicted_doublets.mean(),
    )

    return adata


# ============================================================
# 6. GENERATE QC PLOTS
# ============================================================


def plot_qc(adata, sample_name):

    sample_dir = QC_DIR / sample_name
    sample_dir.mkdir(exist_ok=True)

    # --------------------------------------------------------
    # Violin plots
    # --------------------------------------------------------

    sc.pl.violin(
        adata,
        [
            "n_genes_by_counts",
            "total_counts",
            "pct_counts_mt",
        ],
        jitter=0.4,
        multi_panel=True,
        show=False,
    )

    plt.savefig(
        sample_dir / "01_basic_qc_violin.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
    
    
    # --------------------------------------------------------
    # Boxplot: number of genes detected per cell
    # --------------------------------------------------------

    plt.figure(figsize=(5, 6))

    plt.boxplot(
        adata.obs["n_genes_by_counts"]
    )

    plt.ylabel("Number of genes detected per cell")
    plt.title(f"{sample_name}: n_genes_by_counts")

    plt.tight_layout()

    plt.savefig(
        sample_dir / "01b_n_genes_boxplot.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
    
    
    # --------------------------------------------------------
    # Boxplot: total counts per cell
    # --------------------------------------------------------

    plt.figure(figsize=(5, 6))

    plt.boxplot(
        adata.obs["total_counts"]
    )

    plt.ylabel("Total counts per cell")
    plt.title(f"{sample_name}: total_counts")

    plt.tight_layout()

    plt.savefig(
        sample_dir / "01c_total_counts_boxplot.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # --------------------------------------------------------
    # Ribosomal + Hb
    # --------------------------------------------------------

    sc.pl.violin(
        adata,
        [
            "pct_counts_ribo",
            "pct_counts_hb",
            "genes_per_umi",
        ],
        jitter=0.4,
        multi_panel=True,
        show=False,
    )

    plt.savefig(
        sample_dir / "02_additional_qc_violin.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # --------------------------------------------------------
    # Counts vs genes
    # --------------------------------------------------------

    sc.pl.scatter(
        adata,
        x="total_counts",
        y="n_genes_by_counts",
        color="pct_counts_mt",
        show=False,
    )

    plt.savefig(
        sample_dir / "03_counts_vs_genes.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # --------------------------------------------------------
    # Counts vs mitochondrial fraction
    # --------------------------------------------------------

    sc.pl.scatter(
        adata,
        x="total_counts",
        y="pct_counts_mt",
        color="n_genes_by_counts",
        show=False,
    )

    plt.savefig(
        sample_dir / "04_counts_vs_mt.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


    # --------------------------------------------------------
    # Doublet score histogram
    # --------------------------------------------------------

    plt.figure(figsize=(7, 5))

    plt.hist(
        adata.obs["doublet_score"],
        bins=50,
    )

    plt.xlabel("Scrublet doublet score")
    plt.ylabel("Number of cells")
    plt.title(sample_name)

    plt.tight_layout()

    plt.savefig(
        sample_dir / "05_doublet_scores.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# 7. DETERMINE REPLICATE-SPECIFIC THRESHOLDS
# ============================================================


def determine_thresholds(adata):

    # Use log distributions because counts and detected genes
    # are strongly right-skewed.

    log_counts = np.log1p(
        adata.obs["total_counts"]
    )

    log_genes = np.log1p(
        adata.obs["n_genes_by_counts"]
    )

    # Low/high library-size outliers.
    counts_low_log, counts_high_log = mad_limits(
        log_counts,
        nmads=5,
    )

    genes_low_log, genes_high_log = mad_limits(
        log_genes,
        nmads=5,
    )

    counts_low = np.expm1(counts_low_log)
    counts_high = np.expm1(counts_high_log)

    genes_low = np.expm1(genes_low_log)
    genes_high = np.expm1(genes_high_log)


    # --------------------------------------------------------
    # Mitochondrial cutoff
    #
    # Here we use median + 3 MAD.
    # --------------------------------------------------------

    mt = adata.obs["pct_counts_mt"]

    mt_med = np.median(mt)
    mt_mad = median_abs_deviation(mt)

    mt_auto = mt_med + 3 * mt_mad

    # Prevent an unrealistically strict cutoff.
    mt_threshold = max(
        MT_FLOOR,
        mt_auto,
    )

    # But also prevent the adaptive procedure accepting
    # extremely high mitochondrial fractions.
    mt_threshold = min(
        mt_threshold,
        MT_ABSOLUTE_MAX,
    )


    # --------------------------------------------------------
    # Combine data-driven and absolute minimum thresholds.
    # --------------------------------------------------------

    min_counts = max(
        MIN_COUNTS,
        counts_low,
    )

    min_genes = max(
        MIN_GENES,
        genes_low,
    )


    thresholds = {
        "min_counts": min_counts,
        "max_counts": counts_high,
        "min_genes": min_genes,
        "max_genes": genes_high,
        "max_pct_mt": mt_threshold,
    }

    return thresholds


# ============================================================
# 8. FLAG LOW-QUALITY CELLS
# ============================================================


def flag_cells(adata, thresholds):

    adata.obs["qc_low_counts"] = (
        adata.obs["total_counts"]
        < thresholds["min_counts"]
    )

    adata.obs["qc_high_counts"] = (
        adata.obs["total_counts"]
        > thresholds["max_counts"]
    )

    adata.obs["qc_low_genes"] = (
        adata.obs["n_genes_by_counts"]
        < thresholds["min_genes"]
    )

    adata.obs["qc_high_genes"] = (
        adata.obs["n_genes_by_counts"]
        > thresholds["max_genes"]
    )

    adata.obs["qc_high_mt"] = (
        adata.obs["pct_counts_mt"]
        > thresholds["max_pct_mt"]
    )


    # --------------------------------------------------------
    # Recommended filtering strategy:
    #
    # High genes/counts alone should NOT automatically be
    # considered bad if Scrublet says singlet.
    #
    # They can represent genuinely large/transcriptionally
    # active biological cells.
    # --------------------------------------------------------

    adata.obs["qc_fail"] = (
        adata.obs["qc_low_counts"]
        |
        adata.obs["qc_low_genes"]
        |
        adata.obs["qc_high_mt"]
        |
        adata.obs["predicted_doublet"]
    )

    return adata


# ============================================================
# 9. PROCESS EACH REPLICATE
# ============================================================


processed_samples = {}

summary_before = []
summary_after = []

threshold_records = []


for sample_name, file_path in SAMPLES.items():

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    adata = load_sample(
        sample_name,
        file_path,
    )


    # --------------------------------------------------------
    # Gene annotations
    # --------------------------------------------------------

    adata = annotate_qc_genes(adata)


    # --------------------------------------------------------
    # QC metrics
    # --------------------------------------------------------

    adata = calculate_qc(adata)


    # --------------------------------------------------------
    # Doublets
    # --------------------------------------------------------

    adata = run_scrublet(adata)


    # --------------------------------------------------------
    # Before-QC summary
    # --------------------------------------------------------

    summary_before.append(
        summarize_sample(
            adata,
            sample_name,
            "before_QC",
        )
    )


    # --------------------------------------------------------
    # Initial QC plots
    # --------------------------------------------------------

    plot_qc(
        adata,
        sample_name,
    )


    # --------------------------------------------------------
    # Derive thresholds
    # --------------------------------------------------------

    thresholds = determine_thresholds(adata)

    print("\nQC thresholds:")
    for k, v in thresholds.items():
        print(f"{k:20s}: {v:.2f}")


    threshold_records.append(
        {
            "sample": sample_name,
            **thresholds,
        }
    )


    # --------------------------------------------------------
    # Flag cells
    # --------------------------------------------------------

    adata = flag_cells(
        adata,
        thresholds,
    )


    # --------------------------------------------------------
    # Print failure counts
    # --------------------------------------------------------

    print("\nQC flags:")

    qc_columns = [
        "qc_low_counts",
        "qc_high_counts",
        "qc_low_genes",
        "qc_high_genes",
        "qc_high_mt",
        "predicted_doublet",
        "qc_fail",
    ]

    for col in qc_columns:

        number = adata.obs[col].sum()
        percent = 100 * number / adata.n_obs

        print(
            f"{col:25s}: "
            f"{number:6d} "
            f"({percent:5.2f}%)"
        )


    # --------------------------------------------------------
    # Save all cell-level QC information
    # --------------------------------------------------------

    adata.obs.to_csv(
        QC_DIR / sample_name / "cell_qc_metrics.csv"
    )


    # --------------------------------------------------------
    # Filter cells
    # --------------------------------------------------------

    keep = ~adata.obs["qc_fail"]

    clean = adata[keep].copy()


    # --------------------------------------------------------
    # Remove genes expressed in extremely few cells
    # AFTER cell QC.
    # --------------------------------------------------------

    sc.pp.filter_genes(
        clean,
        min_cells=3,
    )


    # --------------------------------------------------------
    # After-QC summary
    # --------------------------------------------------------

    summary_after.append(
        summarize_sample(
            clean,
            sample_name,
            "after_QC",
        )
    )


    print(
        f"\nCells retained: "
        f"{clean.n_obs:,} / {adata.n_obs:,}"
    )


    # --------------------------------------------------------
    # Save replicate
    # --------------------------------------------------------

    clean.write_h5ad(
        QC_DIR / sample_name / f"{sample_name}_QC.h5ad"
    )

    processed_samples[sample_name] = clean


# ============================================================
# 10. SAVE QC TABLES
# ============================================================


summary_before_df = pd.concat(
    summary_before,
    ignore_index=True,
)

summary_after_df = pd.concat(
    summary_after,
    ignore_index=True,
)

threshold_df = pd.DataFrame(
    threshold_records
)


summary_before_df.to_csv(
    QC_DIR / "QC_summary_before.csv",
    index=False,
)

summary_after_df.to_csv(
    QC_DIR / "QC_summary_after.csv",
    index=False,
)

threshold_df.to_csv(
    QC_DIR / "QC_thresholds.csv",
    index=False,
)


# ============================================================
# 11. COMBINE THE THREE CLEAN REPLICATES
# ============================================================


combined = sc.concat(
    processed_samples,
    label="replicate",
    join="outer",
    index_unique="-",
)


print("\n")
print("=" * 70)
print("Combined post-QC dataset")
print("=" * 70)

print(combined)


# Save raw-count combined dataset BEFORE normalization.
combined.write_h5ad(
    QC_DIR / "all_replicates_QC_raw_counts.h5ad"
)


# ============================================================
# 12. REPLICATE-LEVEL POST-QC VISUALIZATION
# ============================================================


# Violin comparison across samples.

sc.pl.violin(
    combined,
    [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
    ],
    groupby="replicate",
    rotation=45,
    multi_panel=True,
    show=False,
)

plt.savefig(
    QC_DIR / "replicate_comparison_violin.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 13. NORMALIZED COPY FOR PCA / UMAP QC ONLY
# ============================================================


# Do NOT overwrite raw-count object.
diagnostic = combined.copy()


# Library-size normalization.
sc.pp.normalize_total(
    diagnostic,
    target_sum=1e4,
)


# log(1+x)
sc.pp.log1p(diagnostic)


# Highly variable genes across replicates.
sc.pp.highly_variable_genes(
    diagnostic,
    n_top_genes=3000,
    batch_key="replicate",
)


diagnostic = diagnostic[
    :,
    diagnostic.var["highly_variable"]
].copy()


# Scale.
sc.pp.scale(
    diagnostic,
    max_value=10,
)


# PCA.
sc.tl.pca(
    diagnostic,
    n_comps=50,
)


# PCA plot by replicate.
sc.pl.pca(
    diagnostic,
    color=[
        "replicate",
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
    ],
    show=False,
)

plt.savefig(
    QC_DIR / "postQC_PCA.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# Nearest-neighbor graph.
sc.pp.neighbors(
    diagnostic,
    n_neighbors=15,
    n_pcs=30,
)


# UMAP.
sc.tl.umap(
    diagnostic,
    random_state=42,
)


# UMAP colored by replicate and QC characteristics.
sc.pl.umap(
    diagnostic,
    color=[
        "replicate",
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
    ],
    ncols=2,
    show=False,
)

plt.savefig(
    QC_DIR / "postQC_UMAP.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


diagnostic.write_h5ad(
    QC_DIR / "all_replicates_postQC_diagnostic.h5ad"
)


# ============================================================
# 14. FINAL CELL NUMBERS
# ============================================================


cell_counts = (
    combined.obs
    .groupby("replicate", observed=True)
    .size()
    .rename("cells_after_QC")
    .reset_index()
)

cell_counts.to_csv(
    QC_DIR / "cells_after_QC.csv",
    index=False,
)


print("\nFinal retained cells:")
print(cell_counts)

print("\nQC complete.")