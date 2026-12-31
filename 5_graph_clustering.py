# ============================================================
# LEIDEN GRAPH CLUSTERING
#
# Input:
# qc/neighbors_and_umap/
#     all_replicates_neighbors_UMAP.h5ad
#
# Outputs:
# qc/clustering/
# ============================================================


# ============================================================
# 1. IMPORT PACKAGES
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
)


# ============================================================
# 2. SETTINGS
# ============================================================

INPUT_FILE = Path(
    "qc/neighbors_and_umap/"
    "all_replicates_neighbors_UMAP.h5ad"
)

CLUSTER_DIR = Path(
    "qc/clustering"
)

CLUSTER_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Test several Leiden resolutions.
RESOLUTIONS = [
    0.2,
    0.4,
    0.6,
    0.8,
    1.0,
    1.2,
]


# Primary clustering used for subsequent annotation.
#
# This can be changed after reviewing the resolution plots.
PRIMARY_RESOLUTION = 0.6


# Leiden settings.
LEIDEN_FLAVOR = "igraph"
N_ITERATIONS = 2
RANDOM_SEED = 42


# Replicate metadata column.
BATCH_KEY = "replicate"


# Save SVG in addition to PNG.
SAVE_SVG = True


# ============================================================
# 3. FIGURE-SAVING FUNCTION
# ============================================================

def save_current_figure(
    filename,
    dpi=300,
):

    figure = plt.gcf()

    figure.savefig(
        CLUSTER_DIR / f"{filename}.png",
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    if SAVE_SVG:

        figure.savefig(
            CLUSTER_DIR / f"{filename}.svg",
            format="svg",
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(figure)


# ============================================================
# 4. FUNCTION FOR CREATING RESOLUTION KEYS
# ============================================================

def resolution_key(
    resolution,
):

    resolution_text = (
        f"{resolution:.2f}"
        .replace(".", "_")
    )

    return (
        f"leiden_res_"
        f"{resolution_text}"
    )


# ============================================================
# 5. LOAD THE NEIGHBOR-GRAPH AND UMAP OBJECT
# ============================================================

print("=" * 70)
print("Loading neighbor-graph and UMAP data")
print("=" * 70)


adata = sc.read_h5ad(
    INPUT_FILE
)


print(adata)


# ============================================================
# 6. CHECK THAT THE NEIGHBOR GRAPH EXISTS
# ============================================================

required_obsp = [
    "distances",
    "connectivities",
]


for matrix_name in required_obsp:

    if matrix_name not in adata.obsp:

        raise KeyError(
            f"\nadata.obsp['{matrix_name}'] "
            "was not found.\n"
            "Run the nearest-neighbor graph "
            "construction first."
        )


if "neighbors" not in adata.uns:

    raise KeyError(
        "\nadata.uns['neighbors'] was not found."
    )


print(
    "\nNeighbor-graph parameters:"
)


print(
    adata.uns[
        "neighbors"
    ][
        "params"
    ]
)


# ============================================================
# 7. CHECK THAT UMAP EXISTS
# ============================================================

if "X_umap" not in adata.obsm:

    raise KeyError(
        "\nadata.obsm['X_umap'] was not found.\n"
        "Run UMAP before plotting clusters."
    )


# ============================================================
# 8. IDENTIFY THE REPLICATE COLUMN
# ============================================================

if BATCH_KEY not in adata.obs.columns:

    if "sample" in adata.obs.columns:

        print(
            "\n'replicate' was not found."
            "\nUsing 'sample' instead."
        )

        BATCH_KEY = "sample"

    else:

        raise KeyError(
            "\nNo replicate column was found.\n"
            "Expected either 'replicate' or 'sample'.\n\n"
            f"Available columns:\n"
            f"{adata.obs.columns.tolist()}"
        )


adata.obs[BATCH_KEY] = (
    adata.obs[BATCH_KEY]
    .astype("category")
    .cat.remove_unused_categories()
)


print("\nCells per replicate:")


print(
    adata.obs[BATCH_KEY]
    .value_counts()
    .sort_index()
)


# ============================================================
# 9. CHOOSE POINT SIZE
# ============================================================

POINT_SIZE = max(
    2,
    min(
        15,
        12_000 / adata.n_obs,
    ),
)


print(
    "\nUMAP point size:",
    f"{POINT_SIZE:.2f}",
)


# ============================================================
# 10. RUN LEIDEN AT MULTIPLE RESOLUTIONS
# ============================================================

print("\n")
print("=" * 70)
print("Running Leiden clustering")
print("=" * 70)


resolution_records = []


for resolution in RESOLUTIONS:

    key = resolution_key(
        resolution
    )


    print(
        f"\nResolution {resolution:.2f}"
        f" -> {key}"
    )


    sc.tl.leiden(
        adata,
        resolution=resolution,
        key_added=key,
        flavor=LEIDEN_FLAVOR,
        directed=False,
        use_weights=True,
        n_iterations=N_ITERATIONS,
        random_state=RANDOM_SEED,
    )


    adata.obs[key] = (
        adata.obs[key]
        .astype("category")
        .cat.remove_unused_categories()
    )


    number_of_clusters = (
        adata.obs[key]
        .nunique()
    )


    cluster_sizes = (
        adata.obs[key]
        .value_counts()
    )


    smallest_cluster = int(
        cluster_sizes.min()
    )


    largest_cluster = int(
        cluster_sizes.max()
    )


    resolution_records.append(
        {
            "resolution": resolution,
            "key": key,
            "number_of_clusters": (
                number_of_clusters
            ),
            "smallest_cluster": (
                smallest_cluster
            ),
            "largest_cluster": (
                largest_cluster
            ),
        }
    )


    print(
        f"Clusters identified: "
        f"{number_of_clusters}"
    )


    print(
        f"Smallest cluster: "
        f"{smallest_cluster} cells"
    )


    print(
        f"Largest cluster: "
        f"{largest_cluster} cells"
    )


# ============================================================
# 11. SAVE RESOLUTION SUMMARY
# ============================================================

resolution_summary = pd.DataFrame(
    resolution_records
)


resolution_summary.to_csv(
    CLUSTER_DIR
    / "Leiden_resolution_summary.csv",
    index=False,
)


print(
    "\nResolution summary:"
)


print(
    resolution_summary
)


# ============================================================
# 12. DEFINE THE PRIMARY CLUSTERING
# ============================================================

PRIMARY_KEY = resolution_key(
    PRIMARY_RESOLUTION
)


if PRIMARY_KEY not in adata.obs.columns:

    raise KeyError(
        f"\nPrimary resolution key "
        f"{PRIMARY_KEY!r} was not created."
    )


# Copy the selected resolution into a simple "leiden" column.
adata.obs["leiden"] = (
    adata.obs[
        PRIMARY_KEY
    ]
    .copy()
)


adata.obs["leiden"] = (
    adata.obs["leiden"]
    .astype("category")
    .cat.remove_unused_categories()
)


number_of_primary_clusters = (
    adata.obs[
        "leiden"
    ]
    .nunique()
)


print(
    f"\nPrimary resolution: "
    f"{PRIMARY_RESOLUTION}"
)


print(
    f"Primary clusters: "
    f"{number_of_primary_clusters}"
)


# ============================================================
# 13. UMAP OF ALL TESTED RESOLUTIONS
# ============================================================

resolution_keys = [
    resolution_key(
        resolution
    )
    for resolution in RESOLUTIONS
]


sc.pl.umap(
    adata,
    color=resolution_keys,
    size=POINT_SIZE,
    ncols=2,
    frameon=False,
    legend_loc="on data",
    legend_fontsize=8,
    show=False,
)


save_current_figure(
    "UMAP_Leiden_resolution_comparison"
)


# ============================================================
# 14. PRIMARY LEIDEN UMAP
# ============================================================

sc.pl.umap(
    adata,
    color="leiden",
    size=POINT_SIZE,
    frameon=False,
    legend_loc="on data",
    legend_fontsize=9,
    title=(
        f"Leiden clusters "
        f"resolution {PRIMARY_RESOLUTION}"
    ),
    show=False,
)


save_current_figure(
    "UMAP_primary_Leiden_clusters"
)


# ============================================================
# 15. PRIMARY CLUSTERS WITH RIGHT-SIDE LEGEND
# ============================================================

sc.pl.umap(
    adata,
    color="leiden",
    size=POINT_SIZE,
    frameon=False,
    legend_loc="right margin",
    title=(
        f"Leiden clusters "
        f"resolution {PRIMARY_RESOLUTION}"
    ),
    show=False,
)


save_current_figure(
    "UMAP_primary_Leiden_clusters_legend"
)


# ============================================================
# 16. PRIMARY CLUSTERS WITH GRAPH EDGES
# ============================================================

sc.pl.umap(
    adata,
    color="leiden",
    size=POINT_SIZE,
    frameon=False,
    legend_loc="on data",
    legend_fontsize=8,
    edges=True,
    edges_width=0.05,
    edges_color="lightgray",
    title="Leiden clusters with graph edges",
    show=False,
)


save_current_figure(
    "UMAP_Leiden_neighbor_graph"
)


# ============================================================
# 17. CLUSTERS AND REPLICATES
# ============================================================

sc.pl.umap(
    adata,
    color=[
        "leiden",
        BATCH_KEY,
    ],
    size=POINT_SIZE,
    ncols=2,
    frameon=False,
    show=False,
)


save_current_figure(
    "UMAP_Leiden_and_replicate"
)


# ============================================================
# 18. CLUSTERS AND QC METRICS
# ============================================================

qc_colors = [
    column
    for column in [
        "leiden",
        BATCH_KEY,
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
        "predicted_doublet",
    ]
    if column in adata.obs.columns
]


sc.pl.umap(
    adata,
    color=qc_colors,
    size=POINT_SIZE,
    ncols=2,
    frameon=False,
    wspace=0.4,
    show=False,
)


save_current_figure(
    "UMAP_Leiden_QC_metrics"
)


# ============================================================
# 19. CLUSTER SIZE TABLE
# ============================================================

cluster_sizes = (
    adata.obs[
        "leiden"
    ]
    .value_counts()
    .sort_index()
    .rename(
        "number_of_cells"
    )
    .to_frame()
)


cluster_sizes[
    "percentage_of_cells"
] = (
    100
    * cluster_sizes[
        "number_of_cells"
    ]
    / adata.n_obs
)


cluster_sizes.index.name = (
    "leiden_cluster"
)


cluster_sizes.to_csv(
    CLUSTER_DIR
    / "Leiden_cluster_sizes.csv"
)


print(
    "\nPrimary cluster sizes:"
)


print(
    cluster_sizes
)


# ============================================================
# 20. CLUSTER SIZE BAR PLOT
# ============================================================

figure, axis = plt.subplots(
    figsize=(9, 5)
)


axis.bar(
    cluster_sizes.index.astype(str),
    cluster_sizes[
        "number_of_cells"
    ],
    color="#4C78A8",
)


axis.set_xlabel(
    "Leiden cluster"
)


axis.set_ylabel(
    "Number of cells"
)


axis.set_title(
    f"Cluster sizes at resolution "
    f"{PRIMARY_RESOLUTION}"
)


axis.grid(
    axis="y",
    alpha=0.25,
)


figure.tight_layout()


figure.savefig(
    CLUSTER_DIR
    / "Leiden_cluster_sizes.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)


if SAVE_SVG:

    figure.savefig(
        CLUSTER_DIR
        / "Leiden_cluster_sizes.svg",
        bbox_inches="tight",
        facecolor="white",
    )


plt.close(figure)


# ============================================================
# 21. REPLICATE COUNTS PER CLUSTER
# ============================================================

cluster_replicate_counts = pd.crosstab(
    adata.obs[
        "leiden"
    ],
    adata.obs[
        BATCH_KEY
    ],
)


cluster_replicate_counts.index.name = (
    "leiden_cluster"
)


cluster_replicate_counts.to_csv(
    CLUSTER_DIR
    / "cluster_replicate_counts.csv"
)


print(
    "\nReplicate counts per cluster:"
)


print(
    cluster_replicate_counts
)


# ============================================================
# 22. REPLICATE COMPOSITION WITHIN EACH CLUSTER
# ============================================================

cluster_replicate_proportions = (
    pd.crosstab(
        adata.obs[
            "leiden"
        ],
        adata.obs[
            BATCH_KEY
        ],
        normalize="index",
    )
    * 100
)


cluster_replicate_proportions.index.name = (
    "leiden_cluster"
)


cluster_replicate_proportions.to_csv(
    CLUSTER_DIR
    / "cluster_replicate_percentages.csv"
)


print(
    "\nReplicate percentage within each cluster:"
)


print(
    cluster_replicate_proportions.round(2)
)


# ============================================================
# 23. CLUSTER REPLICATE-COMPOSITION BAR PLOT
# ============================================================

axis = (
    cluster_replicate_proportions
    .plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6),
        colormap="tab10",
        width=0.85,
    )
)


axis.set_xlabel(
    "Leiden cluster"
)


axis.set_ylabel(
    "Replicate composition (%)"
)


axis.set_title(
    "Replicate composition within Leiden clusters"
)


axis.legend(
    title=BATCH_KEY,
    bbox_to_anchor=(
        1.02,
        1,
    ),
    loc="upper left",
)


axis.grid(
    axis="y",
    alpha=0.2,
)


plt.tight_layout()


save_current_figure(
    "Leiden_cluster_replicate_composition"
)


# ============================================================
# 24. FRACTION OF EACH REPLICATE ASSIGNED TO EACH CLUSTER
# ============================================================

replicate_cluster_percentages = (
    pd.crosstab(
        adata.obs[
            "leiden"
        ],
        adata.obs[
            BATCH_KEY
        ],
        normalize="columns",
    )
    * 100
)


replicate_cluster_percentages.index.name = (
    "leiden_cluster"
)


replicate_cluster_percentages.to_csv(
    CLUSTER_DIR
    / "replicate_cluster_percentages.csv"
)


# ============================================================
# 25. CLUSTER-LEVEL QC SUMMARY
# ============================================================

cluster_qc_summary = (
    cluster_sizes
    .reset_index()
)


grouped = adata.obs.groupby(
    "leiden",
    observed=True,
)


numeric_qc_columns = [
    column
    for column in [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
        "same_replicate_neighbor_fraction",
    ]
    if column in adata.obs.columns
]


for column in numeric_qc_columns:

    medians = (
        grouped[
            column
        ]
        .median()
    )


    means = (
        grouped[
            column
        ]
        .mean()
    )


    cluster_qc_summary[
        f"median_{column}"
    ] = (
        cluster_qc_summary[
            "leiden_cluster"
        ]
        .map(medians)
    )


    cluster_qc_summary[
        f"mean_{column}"
    ] = (
        cluster_qc_summary[
            "leiden_cluster"
        ]
        .map(means)
    )


# Predicted doublet fraction per cluster.
if "predicted_doublet" in adata.obs.columns:

    predicted_doublet_fraction = (
        grouped[
            "predicted_doublet"
        ]
        .mean()
        * 100
    )


    cluster_qc_summary[
        "predicted_doublet_percent"
    ] = (
        cluster_qc_summary[
            "leiden_cluster"
        ]
        .map(
            predicted_doublet_fraction
        )
    )


# Maximum replicate contribution to each cluster.
maximum_replicate_fraction = (
    cluster_replicate_proportions
    .max(axis=1)
)


dominant_replicate = (
    cluster_replicate_proportions
    .idxmax(axis=1)
)


cluster_qc_summary[
    "dominant_replicate"
] = (
    cluster_qc_summary[
        "leiden_cluster"
    ]
    .map(
        dominant_replicate
    )
)


cluster_qc_summary[
    "maximum_replicate_percent"
] = (
    cluster_qc_summary[
        "leiden_cluster"
    ]
    .map(
        maximum_replicate_fraction
    )
)


cluster_qc_summary.to_csv(
    CLUSTER_DIR
    / "Leiden_cluster_QC_summary.csv",
    index=False,
)


# ============================================================
# 26. SILHOUETTE SCORE AT EACH RESOLUTION
# ============================================================

# Silhouette is only a supporting mathematical diagnostic.
# It should not determine the biological resolution by itself.

if "X_pca" not in adata.obsm:

    raise KeyError(
        "PCA coordinates were not found."
    )


neighbor_parameters = (
    adata.uns[
        "neighbors"
    ][
        "params"
    ]
)


pcs_used = neighbor_parameters.get(
    "n_pcs",
    adata.obsm[
        "X_pca"
    ].shape[1],
)


if pcs_used is None:

    pcs_used = adata.obsm[
        "X_pca"
    ].shape[1]


pca_representation = (
    adata.obsm[
        "X_pca"
    ][
        :,
        :pcs_used,
    ]
)


silhouette_records = []


for resolution in RESOLUTIONS:

    key = resolution_key(
        resolution
    )


    cluster_labels = (
        adata.obs[key]
        .astype(str)
        .to_numpy()
    )


    number_of_clusters = len(
        np.unique(
            cluster_labels
        )
    )


    if (
        number_of_clusters > 1
        and number_of_clusters
        < adata.n_obs
    ):

        # For large datasets, calculate the score
        # on a reproducible sample.
        sample_size = min(
            10_000,
            adata.n_obs,
        )


        score = silhouette_score(
            pca_representation,
            cluster_labels,
            metric="euclidean",
            sample_size=sample_size,
            random_state=RANDOM_SEED,
        )

    else:

        score = np.nan


    silhouette_records.append(
        {
            "resolution": resolution,
            "cluster_key": key,
            "number_of_clusters": (
                number_of_clusters
            ),
            "silhouette_score": score,
        }
    )


silhouette_table = pd.DataFrame(
    silhouette_records
)


silhouette_table.to_csv(
    CLUSTER_DIR
    / "Leiden_silhouette_scores.csv",
    index=False,
)


print(
    "\nSilhouette scores:"
)


print(
    silhouette_table
)


# ============================================================
# 27. COMPARE ADJACENT RESOLUTIONS
# ============================================================

# Adjusted Rand Index measures similarity between
# two cluster assignments.
#
# 1.0 = identical assignments
# 0.0 = similarity expected by chance

resolution_stability_records = []


for index in range(
    len(RESOLUTIONS) - 1
):

    resolution_a = (
        RESOLUTIONS[index]
    )


    resolution_b = (
        RESOLUTIONS[index + 1]
    )


    key_a = resolution_key(
        resolution_a
    )


    key_b = resolution_key(
        resolution_b
    )


    ari = adjusted_rand_score(
        adata.obs[
            key_a
        ].astype(str),
        adata.obs[
            key_b
        ].astype(str),
    )


    resolution_stability_records.append(
        {
            "resolution_a": resolution_a,
            "resolution_b": resolution_b,
            "cluster_key_a": key_a,
            "cluster_key_b": key_b,
            "adjusted_rand_index": ari,
        }
    )


resolution_stability = pd.DataFrame(
    resolution_stability_records
)


resolution_stability.to_csv(
    CLUSTER_DIR
    / "Leiden_resolution_stability.csv",
    index=False,
)


print(
    "\nAdjacent-resolution stability:"
)


print(
    resolution_stability
)


# ============================================================
# 28. PLOT NUMBER OF CLUSTERS BY RESOLUTION
# ============================================================

figure, axis = plt.subplots(
    figsize=(7, 5)
)


axis.plot(
    resolution_summary[
        "resolution"
    ],
    resolution_summary[
        "number_of_clusters"
    ],
    marker="o",
    linewidth=1.5,
)


axis.axvline(
    PRIMARY_RESOLUTION,
    color="red",
    linestyle="--",
    alpha=0.7,
    label=(
        f"Primary resolution "
        f"{PRIMARY_RESOLUTION}"
    ),
)


axis.set_xlabel(
    "Leiden resolution"
)


axis.set_ylabel(
    "Number of clusters"
)


axis.set_title(
    "Cluster number across Leiden resolutions"
)


axis.legend()


axis.grid(
    alpha=0.25,
)


figure.tight_layout()


figure.savefig(
    CLUSTER_DIR
    / "Leiden_clusters_by_resolution.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)


if SAVE_SVG:

    figure.savefig(
        CLUSTER_DIR
        / "Leiden_clusters_by_resolution.svg",
        bbox_inches="tight",
        facecolor="white",
    )


plt.close(figure)


# ============================================================
# 29. SAVE CELL-LEVEL CLUSTER ASSIGNMENTS
# ============================================================

cluster_assignment_columns = (
    [BATCH_KEY, "leiden"]
    + resolution_keys
)


additional_metadata = [
    column
    for column in [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
        "predicted_doublet",
    ]
    if column in adata.obs.columns
]


cluster_assignment_columns.extend(
    additional_metadata
)


# Remove any duplicated column names.
cluster_assignment_columns = list(
    dict.fromkeys(
        cluster_assignment_columns
    )
)


cluster_assignments = (
    adata.obs[
        cluster_assignment_columns
    ]
    .copy()
)


cluster_assignments.index.name = (
    "cell_barcode"
)


cluster_assignments.to_csv(
    CLUSTER_DIR
    / "cell_Leiden_cluster_assignments.csv"
)


# ============================================================
# 30. ADD CLUSTER LABELS TO UMAP COORDINATES
# ============================================================

umap_cluster_table = pd.DataFrame(
    adata.obsm[
        "X_umap"
    ],
    index=adata.obs_names,
    columns=[
        "UMAP1",
        "UMAP2",
    ],
)


umap_cluster_table[
    "leiden"
] = (
    adata.obs[
        "leiden"
    ]
    .reindex(
        umap_cluster_table.index
    )
    .astype(str)
    .to_numpy()
)


umap_cluster_table[
    BATCH_KEY
] = (
    adata.obs[
        BATCH_KEY
    ]
    .reindex(
        umap_cluster_table.index
    )
    .astype(str)
    .to_numpy()
)


umap_cluster_table.index.name = (
    "cell_barcode"
)


umap_cluster_table.to_csv(
    CLUSTER_DIR
    / "UMAP_coordinates_with_Leiden_clusters.csv"
)


# ============================================================
# 31. SAVE THE CLUSTERED ANNDATA OBJECT
# ============================================================

adata.write_h5ad(
    CLUSTER_DIR
    / "all_replicates_Leiden_clustered.h5ad"
)


# ============================================================
# 32. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("Leiden clustering complete")
print("=" * 70)


print(
    f"Cells clustered: "
    f"{adata.n_obs:,}"
)


print(
    f"Resolutions tested: "
    f"{RESOLUTIONS}"
)


print(
    f"Primary resolution: "
    f"{PRIMARY_RESOLUTION}"
)


print(
    f"Primary number of clusters: "
    f"{number_of_primary_clusters}"
)


print(
    f"Leiden flavor: "
    f"{LEIDEN_FLAVOR}"
)


print(
    f"Iterations: "
    f"{N_ITERATIONS}"
)


print(
    f"\nResults saved to:\n"
    f"{CLUSTER_DIR.resolve()}"
)