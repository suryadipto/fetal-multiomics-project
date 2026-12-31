# ============================================================
# DIFFERENTIALLY EXPRESSED GENES AS CLUSTER MARKERS
# Week-18 human cochlea — three replicates
# ============================================================

from pathlib import Path
import re

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt


# ============================================================
# 1. SETTINGS
# ============================================================

INPUT_FILE = Path(
    "qc/marker_gene_annotation/"
    "all_replicates_marker_annotated.h5ad"
)

OUTPUT_DIR = Path("qc/differential_marker_genes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

UMAP_DIR = OUTPUT_DIR / "cluster_marker_umaps"
UMAP_DIR.mkdir(parents=True, exist_ok=True)

# Clustering resolution used for marker discovery
CLUSTER_KEY = "leiden_res_0.50"

RANK_KEY = "rank_genes_leiden_0_50_wilcoxon"
FILTERED_RANK_KEY = "rank_genes_leiden_0_50_filtered"

# Number of markers to retain or plot
TOP_GENES_DOTPLOT = 5
TOP_GENES_UMAP = 5
TOP_GENES_EXPORT = 50

# Marker-table filtering thresholds
MAX_ADJUSTED_P = 0.05
MIN_LOG2_FOLD_CHANGE = 0.50
MIN_FRACTION_IN_CLUSTER = 0.10
MAX_FRACTION_OUTSIDE_CLUSTER = 0.75

# Remove uninformative genes from the filtered marker tables
EXCLUDE_MITOCHONDRIAL = True
EXCLUDE_RIBOSOMAL = True

# Keep hemoglobin genes so erythroid clusters can still be identified.
EXCLUDE_HEMOGLOBIN = False

# If var_names contains gene symbols, leave as None.
#
# If var_names contains Ensembl IDs and symbols are stored in
# adata.raw.var["gene_symbols"], use:
#
# GENE_SYMBOL_COLUMN = "gene_symbols"

GENE_SYMBOL_COLUMN = None

sc.settings.verbosity = 2
sc.settings.set_figure_params(
    dpi=100,
    facecolor="white",
    frameon=False,
)


# ============================================================
# 2. LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE.resolve()}"
    )

adata = sc.read_h5ad(INPUT_FILE)

print(adata)
print(f"Cells: {adata.n_obs:,}")
print(f"Current genes: {adata.n_vars:,}")
print(f"Genes in adata.raw: {adata.raw.n_vars:,}" if adata.raw else "")

if CLUSTER_KEY not in adata.obs:
    raise KeyError(
        f"{CLUSTER_KEY!r} is missing from adata.obs."
    )

if adata.raw is None:
    raise ValueError(
        "adata.raw is missing. Marker testing should use the full "
        "log-normalized expression matrix stored in adata.raw."
    )

if "X_umap" not in adata.obsm:
    raise KeyError(
        "X_umap is missing. Run UMAP before this script."
    )

adata.obs[CLUSTER_KEY] = (
    adata.obs[CLUSTER_KEY].astype("category")
)

cluster_categories = (
    adata.obs[CLUSTER_KEY]
    .cat.categories
    .astype(str)
)

print(f"Clusters: {len(cluster_categories)}")
print(f"Cluster labels: {list(cluster_categories)}")


# ============================================================
# 3. CHECK GENE-SYMBOL CONFIGURATION
# ============================================================

if GENE_SYMBOL_COLUMN is not None:
    if GENE_SYMBOL_COLUMN not in adata.raw.var:
        raise KeyError(
            f"{GENE_SYMBOL_COLUMN!r} is missing from adata.raw.var."
        )

    gene_symbol_map = pd.Series(
        adata.raw.var[GENE_SYMBOL_COLUMN].astype(str).values,
        index=adata.raw.var_names.astype(str),
    )

else:
    gene_symbol_map = pd.Series(
        adata.raw.var_names.astype(str),
        index=adata.raw.var_names.astype(str),
    )


# ============================================================
# 4. CALCULATE CLUSTER DENDROGRAM
# ============================================================

# Explicitly calculate the dendrogram to avoid Scanpy's warning.
# The dendrogram is based on mean PCA representation per cluster.

if "X_pca" in adata.obsm:
    sc.tl.dendrogram(
        adata,
        groupby=CLUSTER_KEY,
        use_rep="X_pca",
    )
else:
    sc.tl.dendrogram(
        adata,
        groupby=CLUSTER_KEY,
    )


# ============================================================
# 5. RANK CLUSTER MARKER GENES
# ============================================================

# Each cluster is compared against all remaining cells.
#
# use_raw=True:
#     uses the full log-normalized gene-expression matrix
#
# method="wilcoxon":
#     non-parametric rank-sum test
#
# pts=True:
#     calculates the fraction of cells expressing each gene
#
# tie_correct=True:
#     applies tie correction to the Wilcoxon calculation

sc.tl.rank_genes_groups(
    adata,
    groupby=CLUSTER_KEY,
    groups="all",
    reference="rest",
    method="wilcoxon",
    use_raw=True,
    corr_method="benjamini-hochberg",
    pts=True,
    tie_correct=True,
    rankby_abs=False,
    key_added=RANK_KEY,
)

print("\nMarker-gene ranking completed.")


# ============================================================
# 6. CREATE SCANPY-FILTERED MARKER RESULTS
# ============================================================

# This creates a second result in which marker genes are retained
# based on expression frequency and fold-change criteria.

sc.tl.filter_rank_genes_groups(
    adata,
    key=RANK_KEY,
    groupby=CLUSTER_KEY,
    use_raw=True,
    key_added=FILTERED_RANK_KEY,
    min_in_group_fraction=MIN_FRACTION_IN_CLUSTER,
    min_fold_change=2 ** MIN_LOG2_FOLD_CHANGE,
    max_out_group_fraction=MAX_FRACTION_OUTSIDE_CLUSTER,
)


# ============================================================
# 7. PLOT TOP RANKED GENES
# ============================================================

sc.pl.rank_genes_groups(
    adata,
    key=RANK_KEY,
    groups=None,
    n_genes=10,
    gene_symbols=GENE_SYMBOL_COLUMN,
    sharey=False,
    show=False,
)

plt.gcf().savefig(
    OUTPUT_DIR / "01_top10_marker_rankings.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close("all")


# ============================================================
# 8. TOP-FIVE MARKER DOTPLOT
# ============================================================

dotplot = sc.pl.rank_genes_groups_dotplot(
    adata,
    key=RANK_KEY,
    groupby=CLUSTER_KEY,
    n_genes=TOP_GENES_DOTPLOT,
    use_raw=True,
    gene_symbols=GENE_SYMBOL_COLUMN,
    standard_scale="var",
    dendrogram=True,
    show=False,
    return_fig=True,
)

dotplot.savefig(
    OUTPUT_DIR / "02_top5_marker_dotplot.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close("all")


# ============================================================
# 9. FILTERED MARKER DOTPLOT
# ============================================================

# The filtered result requires:
# - adequate within-cluster expression
# - minimum fold change
# - limited outside-cluster expression

try:
    filtered_dotplot = sc.pl.rank_genes_groups_dotplot(
        adata,
        key=FILTERED_RANK_KEY,
        groupby=CLUSTER_KEY,
        n_genes=TOP_GENES_DOTPLOT,
        use_raw=True,
        gene_symbols=GENE_SYMBOL_COLUMN,
        standard_scale="var",
        dendrogram=True,
        show=False,
        return_fig=True,
    )

    filtered_dotplot.savefig(
        OUTPUT_DIR / "03_top5_filtered_marker_dotplot.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

except Exception as error:
    print(
        "Filtered marker dotplot could not be generated. "
        "This can happen if one or more clusters have fewer than "
        f"{TOP_GENES_DOTPLOT} genes passing the filters."
    )
    print(f"Scanpy message: {error}")


# ============================================================
# 10. EXTRACT COMPLETE MARKER TABLES
# ============================================================

all_marker_tables = []

for cluster in cluster_categories:
    cluster_df = sc.get.rank_genes_groups_df(
        adata,
        group=cluster,
        key=RANK_KEY,
    )

    cluster_df.insert(
        0,
        "cluster",
        cluster,
    )

    # Add gene symbols when var_names contains Ensembl IDs.
    cluster_df["gene_symbol"] = (
        cluster_df["names"]
        .astype(str)
        .map(gene_symbol_map)
        .fillna(cluster_df["names"].astype(str))
    )

    all_marker_tables.append(cluster_df)

all_markers = pd.concat(
    all_marker_tables,
    ignore_index=True,
)

all_markers.to_csv(
    OUTPUT_DIR / "all_cluster_marker_genes.csv",
    index=False,
)

print(
    f"\nExported {len(all_markers):,} complete marker results."
)


# ============================================================
# 11. IDENTIFY TECHNICAL GENE CATEGORIES
# ============================================================

gene_upper = (
    all_markers["gene_symbol"]
    .astype(str)
    .str.upper()
)

all_markers["is_mitochondrial"] = (
    gene_upper.str.startswith("MT-")
)

all_markers["is_ribosomal"] = (
    gene_upper.str.match(r"^RP[SL][0-9]")
)

all_markers["is_hemoglobin"] = (
    gene_upper.str.match(
        r"^HB(A1|A2|B|D|E1|G1|G2|M|Q1|Z)$"
    )
)


# ============================================================
# 12. FILTER THE EXPORTED MARKER TABLE
# ============================================================

marker_mask = (
    all_markers["pvals_adj"].notna()
    & all_markers["logfoldchanges"].notna()
    & (all_markers["pvals_adj"] <= MAX_ADJUSTED_P)
    & (
        all_markers["logfoldchanges"]
        >= MIN_LOG2_FOLD_CHANGE
    )
)

# Apply expression-frequency filters when Scanpy returned them.
if "pct_nz_group" in all_markers.columns:
    marker_mask &= (
        all_markers["pct_nz_group"]
        >= MIN_FRACTION_IN_CLUSTER
    )

if "pct_nz_reference" in all_markers.columns:
    marker_mask &= (
        all_markers["pct_nz_reference"]
        <= MAX_FRACTION_OUTSIDE_CLUSTER
    )

if EXCLUDE_MITOCHONDRIAL:
    marker_mask &= ~all_markers["is_mitochondrial"]

if EXCLUDE_RIBOSOMAL:
    marker_mask &= ~all_markers["is_ribosomal"]

if EXCLUDE_HEMOGLOBIN:
    marker_mask &= ~all_markers["is_hemoglobin"]

filtered_markers = all_markers.loc[
    marker_mask
].copy()

filtered_markers = filtered_markers.sort_values(
    by=[
        "cluster",
        "scores",
        "logfoldchanges",
    ],
    ascending=[
        True,
        False,
        False,
    ],
)

filtered_markers.to_csv(
    OUTPUT_DIR / "filtered_cluster_marker_genes.csv",
    index=False,
)

print(
    f"Markers passing filters: {len(filtered_markers):,}"
)


# ============================================================
# 13. EXPORT TOP MARKERS PER CLUSTER
# ============================================================

top50_markers = (
    filtered_markers
    .groupby("cluster", observed=True)
    .head(TOP_GENES_EXPORT)
    .copy()
)

top50_markers.to_csv(
    OUTPUT_DIR / "top50_markers_per_cluster.csv",
    index=False,
)

top10_markers = (
    filtered_markers
    .groupby("cluster", observed=True)
    .head(10)
    .copy()
)

top10_markers.to_csv(
    OUTPUT_DIR / "top10_markers_per_cluster.csv",
    index=False,
)


# ============================================================
# 14. CREATE CLUSTER MARKER SUMMARY
# ============================================================

cluster_marker_summary = []

for cluster in cluster_categories:
    cluster_results = filtered_markers.loc[
        filtered_markers["cluster"] == cluster
    ].head(10)

    marker_names = cluster_results[
        "gene_symbol"
    ].astype(str).tolist()

    cluster_marker_summary.append(
        {
            "cluster": cluster,
            "n_cells": int(
                (
                    adata.obs[CLUSTER_KEY].astype(str)
                    == cluster
                ).sum()
            ),
            "n_markers_passing_filters": int(
                (
                    filtered_markers["cluster"]
                    == cluster
                ).sum()
            ),
            "top10_marker_genes": ", ".join(marker_names),
            "proposed_cell_type": "",
            "annotation_confidence": "",
            "notes": "",
        }
    )

cluster_marker_summary = pd.DataFrame(
    cluster_marker_summary
)

cluster_marker_summary.to_csv(
    OUTPUT_DIR / "cluster_marker_annotation_summary.csv",
    index=False,
)


# ============================================================
# 15. GENERATE TOP-MARKER UMAP FOR EVERY CLUSTER
# ============================================================

for cluster in cluster_categories:
    cluster_results = filtered_markers.loc[
        filtered_markers["cluster"] == cluster
    ].head(TOP_GENES_UMAP)

    # If no genes pass the strict filters, fall back to the
    # highest-ranked non-mitochondrial/non-ribosomal genes.
    if cluster_results.empty:
        fallback_mask = (
            (all_markers["cluster"] == cluster)
            & ~all_markers["is_mitochondrial"]
            & ~all_markers["is_ribosomal"]
        )

        cluster_results = (
            all_markers.loc[fallback_mask]
            .head(TOP_GENES_UMAP)
        )

    marker_gene_ids = (
        cluster_results["names"]
        .dropna()
        .astype(str)
        .tolist()
    )

    if not marker_gene_ids:
        print(
            f"No usable markers found for cluster {cluster}; "
            "skipping its UMAP."
        )
        continue

    colors_to_plot = marker_gene_ids + [CLUSTER_KEY]

    fig = sc.pl.umap(
        adata,
        color=colors_to_plot,
        use_raw=True,
        gene_symbols=GENE_SYMBOL_COLUMN,
        legend_loc="on data",
        frameon=False,
        ncols=3,
        size=3,
        color_map="viridis",
        show=False,
        return_fig=True,
    )

    safe_cluster_name = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(cluster),
    )

    fig.savefig(
        UMAP_DIR
        / f"cluster_{safe_cluster_name}_top_markers_umap.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


# ============================================================
# 16. EXAMPLE: PRINT TOP MARKERS FOR EACH CLUSTER
# ============================================================

for cluster in cluster_categories:
    print(f"\nCluster {cluster}")

    columns_to_display = [
        "gene_symbol",
        "scores",
        "logfoldchanges",
        "pvals_adj",
    ]

    if "pct_nz_group" in filtered_markers.columns:
        columns_to_display.append("pct_nz_group")

    if "pct_nz_reference" in filtered_markers.columns:
        columns_to_display.append("pct_nz_reference")

    print(
        filtered_markers.loc[
            filtered_markers["cluster"] == cluster,
            columns_to_display,
        ]
        .head(10)
        .to_string(index=False)
    )


# ============================================================
# 17. SAVE ANNDATA WITH MARKER RESULTS
# ============================================================

FINAL_FILE = (
    OUTPUT_DIR
    / "all_replicates_with_cluster_marker_results.h5ad"
)

# filter_rank_genes_groups stores NaN values in the structured
# 'names' array. Some AnnData/HDF5 versions cannot serialize it.
#
# The filtered results have already been saved as CSV, so remove
# only this problematic filtered Scanpy result before writing.
adata.uns.pop(FILTERED_RANK_KEY, None)

# The complete, unfiltered Wilcoxon results remain available under:
# adata.uns[RANK_KEY]

adata.write_h5ad(
    FINAL_FILE,
    compression="gzip",
)

print("\nDifferential marker analysis completed.")
print(f"Cluster key: {CLUSTER_KEY}")
print(
    "Complete marker table: "
    f"{OUTPUT_DIR / 'all_cluster_marker_genes.csv'}"
)
print(
    "Filtered marker table: "
    f"{OUTPUT_DIR / 'filtered_cluster_marker_genes.csv'}"
)
print(
    "Annotation summary: "
    f"{OUTPUT_DIR / 'cluster_marker_annotation_summary.csv'}"
)
print(f"Final AnnData: {FINAL_FILE}")