# ============================================================
# RE-ASSESS QC AND FILTER CELLS AFTER CLUSTERING
# Week-18 cochlea — three replicates
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt


# ============================================================
# 1. SETTINGS
# ============================================================

INPUT_FILE = Path(
    "qc/clustering/all_replicates_Leiden_clustered.h5ad"
)

OUTPUT_DIR = Path("qc/post_clustering_qc")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Filtering decisions
REMOVE_PREDICTED_DOUBLETS = True

# Optional additional thresholds.
# Leave as None unless justified by your QC plots.
MIN_GENES = None
MAX_GENES = None
MIN_COUNTS = None
MAX_COUNTS = None
MAX_PCT_MT = None

# Add cluster labels only after biological/QC review.
# Example: EXCLUDE_CLUSTERS = ["12", "17"]
EXCLUDE_CLUSTERS = []

# Parameters for rebuilding the analysis after filtering
N_PCS = 50
N_PCS_NEIGHBORS = 30
N_NEIGHBORS = 15
LEIDEN_RESOLUTION = 0.6
RANDOM_STATE = 42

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
        f"Could not find:\n{INPUT_FILE.resolve()}"
    )

adata = sc.read_h5ad(INPUT_FILE)

print(adata)
print(f"Cells before reassessment: {adata.n_obs:,}")

required_columns = [
    "leiden",
    "predicted_doublet",
    "doublet_score",
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
]

missing_columns = [
    column
    for column in required_columns
    if column not in adata.obs
]

if missing_columns:
    raise KeyError(
        "The following required columns are missing from adata.obs:\n"
        f"{missing_columns}"
    )

if "X_umap" not in adata.obsm:
    raise KeyError(
        "X_umap is missing. Run neighbors and UMAP first."
    )

# Identify the replicate/sample column.
if "replicate" in adata.obs:
    BATCH_KEY = "replicate"
elif "sample" in adata.obs:
    BATCH_KEY = "sample"
else:
    BATCH_KEY = None

adata.obs["leiden"] = adata.obs["leiden"].astype("category")


# ============================================================
# 3. ENSURE LOG QC COLUMNS EXIST
# ============================================================

if "log1p_total_counts" not in adata.obs:
    adata.obs["log1p_total_counts"] = np.log1p(
        adata.obs["total_counts"].astype(float)
    )

if "log1p_n_genes_by_counts" not in adata.obs:
    adata.obs["log1p_n_genes_by_counts"] = np.log1p(
        adata.obs["n_genes_by_counts"].astype(float)
    )


# ============================================================
# 4. STANDARDIZE DOUBLET CALLS
# ============================================================

def convert_to_boolean(series):
    """Convert common doublet-call formats to Boolean."""

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).ne(0)

    positive_values = {
        "true",
        "t",
        "1",
        "yes",
        "y",
        "doublet",
        "predicted_doublet",
    }

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(positive_values)
    )


adata.obs["predicted_doublet_bool"] = convert_to_boolean(
    adata.obs["predicted_doublet"]
)


# ============================================================
# 5. REASSESS DOUBLETS ON THE UMAP
# ============================================================

fig = sc.pl.umap(
    adata,
    color=[
        "leiden",
        "predicted_doublet",
        "doublet_score",
    ],
    wspace=0.5,
    ncols=3,
    size=3,
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "01_umap_doublet_reassessment.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 6. REASSESS OTHER QC METRICS ON THE UMAP
# ============================================================

fig = sc.pl.umap(
    adata,
    color=[
        "leiden",
        "log1p_total_counts",
        "pct_counts_mt",
        "log1p_n_genes_by_counts",
    ],
    wspace=0.5,
    ncols=2,
    size=3,
    color_map="viridis",
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "02_umap_qc_metrics.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 7. QC DISTRIBUTIONS BY CLUSTER
# ============================================================

sc.pl.violin(
    adata,
    keys=[
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
    ],
    groupby="leiden",
    stripplot=False,
    rotation=90,
    multi_panel=True,
    show=False,
)

plt.gcf().savefig(
    OUTPUT_DIR / "03_qc_metrics_by_leiden_cluster.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close()


# ============================================================
# 8. EXPORT CLUSTER-LEVEL QC SUMMARY
# ============================================================

grouped = adata.obs.groupby(
    "leiden",
    observed=True,
)

cluster_qc = grouped.size().rename("n_cells").to_frame()

cluster_qc["fraction_of_dataset"] = (
    cluster_qc["n_cells"] / adata.n_obs
)

for metric in [
    "total_counts",
    "n_genes_by_counts",
    "pct_counts_mt",
    "doublet_score",
]:
    cluster_qc[f"median_{metric}"] = grouped[metric].median()
    cluster_qc[f"mean_{metric}"] = grouped[metric].mean()

cluster_qc["predicted_doublet_fraction"] = (
    grouped["predicted_doublet_bool"].mean()
)

cluster_qc.reset_index().to_csv(
    OUTPUT_DIR / "cluster_qc_summary.csv",
    index=False,
)

print("\nCluster-level QC summary:")
print(cluster_qc)


# ============================================================
# 9. EXPORT CLUSTER × REPLICATE COMPOSITION
# ============================================================

if BATCH_KEY is not None:
    cluster_replicate_counts = pd.crosstab(
        adata.obs["leiden"],
        adata.obs[BATCH_KEY],
    )

    cluster_replicate_proportions = pd.crosstab(
        adata.obs["leiden"],
        adata.obs[BATCH_KEY],
        normalize="index",
    )

    cluster_replicate_counts.to_csv(
        OUTPUT_DIR / "cluster_by_replicate_counts.csv"
    )

    cluster_replicate_proportions.to_csv(
        OUTPUT_DIR / "cluster_by_replicate_proportions.csv"
    )

    ax = cluster_replicate_proportions.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 5),
        width=0.85,
    )

    ax.set_xlabel("Leiden cluster")
    ax.set_ylabel("Proportion of cluster")
    ax.set_title("Replicate composition of each cluster")

    ax.legend(
        title=BATCH_KEY,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "04_cluster_replicate_composition.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close()


# ============================================================
# 10. BUILD FILTERING MASKS
# ============================================================

filter_masks = {}

if REMOVE_PREDICTED_DOUBLETS:
    filter_masks["predicted_doublet"] = (
        adata.obs["predicted_doublet_bool"]
    )

if MIN_GENES is not None:
    filter_masks[f"genes_below_{MIN_GENES}"] = (
        adata.obs["n_genes_by_counts"] < MIN_GENES
    )

if MAX_GENES is not None:
    filter_masks[f"genes_above_{MAX_GENES}"] = (
        adata.obs["n_genes_by_counts"] > MAX_GENES
    )

if MIN_COUNTS is not None:
    filter_masks[f"counts_below_{MIN_COUNTS}"] = (
        adata.obs["total_counts"] < MIN_COUNTS
    )

if MAX_COUNTS is not None:
    filter_masks[f"counts_above_{MAX_COUNTS}"] = (
        adata.obs["total_counts"] > MAX_COUNTS
    )

if MAX_PCT_MT is not None:
    filter_masks[f"pct_mt_above_{MAX_PCT_MT}"] = (
        adata.obs["pct_counts_mt"] > MAX_PCT_MT
    )

if EXCLUDE_CLUSTERS:
    excluded_clusters = {
        str(cluster) for cluster in EXCLUDE_CLUSTERS
    }

    filter_masks["excluded_cluster"] = (
        adata.obs["leiden"]
        .astype(str)
        .isin(excluded_clusters)
    )


# ============================================================
# 11. RECORD WHY EACH CELL WAS REMOVED
# ============================================================

filter_reason = pd.Series(
    "",
    index=adata.obs_names,
    dtype="object",
)

for reason, mask in filter_masks.items():
    mask = pd.Series(
        mask,
        index=adata.obs_names,
    ).fillna(False)

    selected_cells = mask[mask].index
    previous = filter_reason.loc[selected_cells]

    filter_reason.loc[selected_cells] = np.where(
        previous.eq(""),
        reason,
        previous + ";" + reason,
    )

adata.obs["qc_filter_reason"] = filter_reason
adata.obs["qc_keep"] = filter_reason.eq("")

n_before = adata.n_obs
n_removed = int((~adata.obs["qc_keep"]).sum())
n_retained = int(adata.obs["qc_keep"].sum())

print("\nFiltering summary")
print(f"Cells before filtering: {n_before:,}")
print(f"Cells removed:          {n_removed:,}")
print(f"Cells retained:         {n_retained:,}")
print(f"Percentage retained:    {100 * n_retained / n_before:.2f}%")


# ============================================================
# 12. SAVE ALL CELLS WITH FILTERING ANNOTATIONS
# ============================================================

adata.write_h5ad(
    OUTPUT_DIR / "all_cells_with_QC_filtering_flags.h5ad"
)

removed_cells = adata.obs.loc[
    ~adata.obs["qc_keep"]
].copy()

removed_cells.to_csv(
    OUTPUT_DIR / "removed_cells.csv"
)


# ============================================================
# 13. CREATE FILTERED ANNDATA
# ============================================================

if n_retained == 0:
    raise ValueError(
        "No cells remain. Check the filtering thresholds."
    )

adata_filtered = adata[
    adata.obs["qc_keep"]
].copy()

# Preserve original clustering and UMAP.
adata_filtered.obs["leiden_before_filtering"] = (
    adata_filtered.obs["leiden"]
    .astype(str)
    .astype("category")
)

adata_filtered.obs["umap1_before_filtering"] = (
    adata_filtered.obsm["X_umap"][:, 0]
)

adata_filtered.obs["umap2_before_filtering"] = (
    adata_filtered.obsm["X_umap"][:, 1]
)


# ============================================================
# 14. RESTORE LOG-NORMALIZED EXPRESSION
# ============================================================

# The previous PCA pipeline scaled adata.X.
# Restore log-normalized HVG expression from adata.raw.

if adata_filtered.raw is None:
    raise ValueError(
        "adata.raw is missing. The log-normalized expression "
        "matrix is required to recalculate PCA correctly."
    )

missing_genes = ~adata_filtered.var_names.isin(
    adata_filtered.raw.var_names
)

if missing_genes.any():
    raise KeyError(
        "Some current genes are absent from adata.raw."
    )

adata_filtered.X = (
    adata_filtered.raw[
        :,
        adata_filtered.var_names,
    ].X.copy()
)


# ============================================================
# 15. RECALCULATE PCA
# ============================================================

sc.pp.scale(
    adata_filtered,
    max_value=10,
)

n_pcs_computed = min(
    N_PCS,
    adata_filtered.n_obs - 1,
    adata_filtered.n_vars - 1,
)

sc.tl.pca(
    adata_filtered,
    n_comps=n_pcs_computed,
    svd_solver="arpack",
    random_state=RANDOM_STATE,
)

n_pcs_neighbors = min(
    N_PCS_NEIGHBORS,
    adata_filtered.obsm["X_pca"].shape[1],
)


# ============================================================
# 16. RECALCULATE NEIGHBORS AND UMAP
# ============================================================

sc.pp.neighbors(
    adata_filtered,
    n_neighbors=N_NEIGHBORS,
    n_pcs=n_pcs_neighbors,
    use_rep="X_pca",
    method="umap",
    metric="euclidean",
    random_state=RANDOM_STATE,
)

sc.tl.umap(
    adata_filtered,
    min_dist=0.5,
    spread=1.0,
    random_state=RANDOM_STATE,
)


# ============================================================
# 17. RECALCULATE LEIDEN CLUSTERS
# ============================================================

sc.tl.leiden(
    adata_filtered,
    resolution=LEIDEN_RESOLUTION,
    flavor="igraph",
    directed=False,
    use_weights=True,
    n_iterations=2,
    random_state=RANDOM_STATE,
    key_added="leiden",
)


# ============================================================
# 18. PLOT FINAL FILTERED DATA
# ============================================================

plot_columns = ["leiden"]

if BATCH_KEY is not None:
    plot_columns.append(BATCH_KEY)

fig = sc.pl.umap(
    adata_filtered,
    color=plot_columns,
    ncols=2,
    wspace=0.4,
    size=3,
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "05_filtered_umap_leiden_replicate.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)

fig = sc.pl.umap(
    adata_filtered,
    color=[
        "leiden",
        "log1p_total_counts",
        "pct_counts_mt",
        "log1p_n_genes_by_counts",
    ],
    ncols=2,
    wspace=0.5,
    size=3,
    color_map="viridis",
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "06_filtered_umap_qc_metrics.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 19. SAVE FINAL FILTERED DATASET
# ============================================================

final_file = (
    OUTPUT_DIR
    / "all_replicates_postQC_reclustered.h5ad"
)

adata_filtered.write_h5ad(final_file)

adata_filtered.obs.to_csv(
    OUTPUT_DIR / "filtered_cell_metadata.csv"
)

print("\nPost-clustering QC completed.")
print(f"Final cells: {adata_filtered.n_obs:,}")
print(
    f"Final clusters: "
    f"{adata_filtered.obs['leiden'].nunique()}"
)
print(f"Saved final dataset to:\n{final_file}")