# ============================================================
# NEAREST-NEIGHBOR GRAPH AND UMAP
#
# Input:
# qc/dimensionality_reduction/
#     all_replicates_HVG_normalized_PCA.h5ad
#
# Outputs:
# qc/neighbors_and_umap/
# ============================================================


# ============================================================
# 1. IMPORT PACKAGES
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


# ============================================================
# 2. SETTINGS
# ============================================================

INPUT_FILE = Path(
    "qc/dimensionality_reduction/"
    "all_replicates_HVG_normalized_PCA.h5ad"
)

OUTPUT_DIR = Path(
    "qc/neighbors_and_umap"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Number of nearest neighbors per cell.
N_NEIGHBORS = 15

# Number of PCs used to calculate distances.
#
# Change this after inspecting the PCA scree plot.
N_PCS = 30

# Distance metric in PCA space.
METRIC = "euclidean"

# UMAP parameters.
UMAP_MIN_DIST = 0.5
UMAP_SPREAD = 1.0

# Reproducibility.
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
        OUTPUT_DIR / f"{filename}.png",
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    if SAVE_SVG:

        figure.savefig(
            OUTPUT_DIR / f"{filename}.svg",
            format="svg",
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(figure)


# ============================================================
# 4. LOAD THE PCA OBJECT
# ============================================================

print("=" * 70)
print("Loading PCA data")
print("=" * 70)

adata = sc.read_h5ad(
    INPUT_FILE
)

print(adata)


# ============================================================
# 5. CONFIRM REPLICATE IDENTITIES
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
# 6. CONFIRM PCA IS AVAILABLE
# ============================================================

if "X_pca" not in adata.obsm:

    raise KeyError(
        "\nPCA coordinates were not found in "
        "adata.obsm['X_pca'].\n"
        "Run the PCA script first."
    )


number_of_available_pcs = (
    adata.obsm["X_pca"].shape[1]
)


print(
    "\nAvailable principal components:",
    number_of_available_pcs,
)


if N_PCS > number_of_available_pcs:

    print(
        f"\nRequested {N_PCS} PCs, but only "
        f"{number_of_available_pcs} are available."
    )

    N_PCS = number_of_available_pcs

    print(
        f"Using all {N_PCS} available PCs."
    )


if N_PCS < 2:

    raise ValueError(
        "At least two PCs are required."
    )


# The number of neighbors must be smaller than the
# number of observations.
if N_NEIGHBORS >= adata.n_obs:

    N_NEIGHBORS = adata.n_obs - 1

    print(
        f"\nReducing n_neighbors to "
        f"{N_NEIGHBORS}."
    )


# ============================================================
# 7. CHOOSE A POINT SIZE FOR VISUALIZATION
# ============================================================

# Use smaller points for larger datasets.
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
# 8. CONSTRUCT THE NEAREST-NEIGHBOR GRAPH
# ============================================================

print("\n")
print("=" * 70)
print("Constructing nearest-neighbor graph")
print("=" * 70)


sc.pp.neighbors(
    adata,
    n_neighbors=N_NEIGHBORS,
    n_pcs=N_PCS,
    use_rep="X_pca",
    knn=True,
    method="umap",
    metric=METRIC,
    random_state=RANDOM_SEED,
)


print(
    "\nNeighbor graph complete."
)


print(
    "\nNeighbor parameters:"
)


print(
    adata.uns[
        "neighbors"
    ][
        "params"
    ]
)


# ============================================================
# 9. CONFIRM GRAPH MATRICES WERE CREATED
# ============================================================

if "distances" not in adata.obsp:

    raise KeyError(
        "Neighbor distance matrix was not created."
    )


if "connectivities" not in adata.obsp:

    raise KeyError(
        "Neighbor connectivity matrix was not created."
    )


distance_matrix = (
    adata.obsp[
        "distances"
    ]
)


connectivity_matrix = (
    adata.obsp[
        "connectivities"
    ]
)


print(
    "\nDistance matrix shape:",
    distance_matrix.shape,
)


print(
    "Connectivity matrix shape:",
    connectivity_matrix.shape,
)


print(
    "Nonzero distance relationships:",
    f"{distance_matrix.nnz:,}",
)


print(
    "Nonzero connectivity relationships:",
    f"{connectivity_matrix.nnz:,}",
)


# ============================================================
# 10. SAVE THE SPARSE GRAPH MATRICES
# ============================================================

sparse.save_npz(
    OUTPUT_DIR
    / "nearest_neighbor_distances.npz",
    distance_matrix.tocsr(),
)


sparse.save_npz(
    OUTPUT_DIR
    / "nearest_neighbor_connectivities.npz",
    connectivity_matrix.tocsr(),
)


# ============================================================
# 11. SAVE GRAPH PARAMETERS
# ============================================================

neighbor_parameters = pd.DataFrame(
    {
        "parameter": [
            "n_neighbors",
            "n_pcs",
            "use_rep",
            "metric",
            "method",
            "random_seed",
        ],

        "value": [
            N_NEIGHBORS,
            N_PCS,
            "X_pca",
            METRIC,
            "umap",
            RANDOM_SEED,
        ],
    }
)


neighbor_parameters.to_csv(
    OUTPUT_DIR
    / "nearest_neighbor_parameters.csv",
    index=False,
)


# ============================================================
# 12. CALCULATE UMAP
# ============================================================

print("\n")
print("=" * 70)
print("Calculating UMAP")
print("=" * 70)


sc.tl.umap(
    adata,
    min_dist=UMAP_MIN_DIST,
    spread=UMAP_SPREAD,
    n_components=2,
    init_pos="spectral",
    random_state=RANDOM_SEED,
)


print(
    "\nUMAP complete."
)


print(
    "UMAP coordinate shape:",
    adata.obsm[
        "X_umap"
    ].shape,
)


# ============================================================
# 13. SAVE UMAP PARAMETERS
# ============================================================

umap_parameters = pd.DataFrame(
    {
        "parameter": [
            "min_dist",
            "spread",
            "n_components",
            "initialization",
            "random_seed",
        ],

        "value": [
            UMAP_MIN_DIST,
            UMAP_SPREAD,
            2,
            "spectral",
            RANDOM_SEED,
        ],
    }
)


umap_parameters.to_csv(
    OUTPUT_DIR
    / "UMAP_parameters.csv",
    index=False,
)


# ============================================================
# 14. SAVE UMAP COORDINATES
# ============================================================

umap_coordinates = pd.DataFrame(
    adata.obsm[
        "X_umap"
    ],
    index=adata.obs_names,
    columns=[
        "UMAP1",
        "UMAP2",
    ],
)


metadata_columns = [
    column
    for column in [
        BATCH_KEY,
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
    ]
    if column in adata.obs.columns
]


for column in metadata_columns:

    umap_coordinates[
        column
    ] = (
        adata.obs[
            column
        ]
        .reindex(
            umap_coordinates.index
        )
        .to_numpy()
    )


umap_coordinates.index.name = (
    "cell_barcode"
)


umap_coordinates.to_csv(
    OUTPUT_DIR
    / "UMAP_cell_coordinates.csv"
)


# ============================================================
# 15. UMAP COLORED BY REPLICATE
# ============================================================

sc.pl.umap(
    adata,
    color=BATCH_KEY,
    size=POINT_SIZE,
    frameon=False,
    title="UMAP by replicate",
    show=False,
)


save_current_figure(
    "UMAP_by_replicate"
)


# ============================================================
# 16. UMAP WITH NEIGHBOR-GRAPH EDGES
# ============================================================

# This figure displays a light representation of the graph.
# It can become visually dense for large datasets.

sc.pl.umap(
    adata,
    color=BATCH_KEY,
    size=POINT_SIZE,
    frameon=False,
    edges=True,
    edges_width=0.05,
    edges_color="lightgray",
    title="UMAP with neighbor graph",
    show=False,
)


save_current_figure(
    "UMAP_neighbor_graph"
)


# ============================================================
# 17. UMAP COLORED BY QC METRICS
# ============================================================

qc_colors = [
    column
    for column in [
        BATCH_KEY,
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
    ]
    if column in adata.obs.columns
]


sc.pl.umap(
    adata,
    color=qc_colors,
    size=POINT_SIZE,
    ncols=2,
    frameon=False,
    show=False,
)


save_current_figure(
    "UMAP_QC_metrics"
)


# ============================================================
# 18. CALCULATE LOCAL REPLICATE MIXING
# ============================================================

# For each cell, calculate the fraction of graph neighbors
# belonging to the same replicate.
#
# This is a simple descriptive diagnostic.
# It is not a formal batch-correction metric.

batch_labels = (
    adata.obs[
        BATCH_KEY
    ]
    .astype(str)
    .to_numpy()
)


distance_csr = (
    distance_matrix.tocsr()
)


same_replicate_fraction = np.zeros(
    adata.n_obs,
    dtype=float,
)


number_of_graph_neighbors = np.zeros(
    adata.n_obs,
    dtype=int,
)


for cell_index in range(
    adata.n_obs
):

    start = distance_csr.indptr[
        cell_index
    ]

    end = distance_csr.indptr[
        cell_index + 1
    ]

    neighbor_indices = (
        distance_csr.indices[
            start:end
        ]
    )

    number_of_graph_neighbors[
        cell_index
    ] = len(
        neighbor_indices
    )

    if len(neighbor_indices) == 0:

        same_replicate_fraction[
            cell_index
        ] = np.nan

    else:

        same_replicate_fraction[
            cell_index
        ] = np.mean(
            batch_labels[
                neighbor_indices
            ]
            == batch_labels[
                cell_index
            ]
        )


adata.obs[
    "number_of_graph_neighbors"
] = number_of_graph_neighbors


adata.obs[
    "same_replicate_neighbor_fraction"
] = same_replicate_fraction


# ============================================================
# 19. EXPECTED SAME-REPLICATE FRACTION
# ============================================================

# Expected fraction if neighbors were selected randomly
# according to the overall replicate proportions.

replicate_counts = (
    adata.obs[
        BATCH_KEY
    ]
    .value_counts()
)


expected_same_fraction = {}


for replicate_name, count in (
    replicate_counts.items()
):

    expected_same_fraction[
        str(replicate_name)
    ] = (
        (count - 1)
        / (adata.n_obs - 1)
    )


adata.obs[
    "expected_same_replicate_fraction"
] = [
    expected_same_fraction[
        str(label)
    ]
    for label in batch_labels
]


adata.obs[
    "excess_same_replicate_fraction"
] = (
    adata.obs[
        "same_replicate_neighbor_fraction"
    ]
    - adata.obs[
        "expected_same_replicate_fraction"
    ]
)


# ============================================================
# 20. SUMMARIZE LOCAL REPLICATE MIXING
# ============================================================

mixing_summary = (
    adata.obs
    .groupby(
        BATCH_KEY,
        observed=True,
    )
    .agg(
        number_of_cells=(
            BATCH_KEY,
            "size",
        ),

        mean_same_replicate_fraction=(
            "same_replicate_neighbor_fraction",
            "mean",
        ),

        median_same_replicate_fraction=(
            "same_replicate_neighbor_fraction",
            "median",
        ),

        mean_expected_fraction=(
            "expected_same_replicate_fraction",
            "mean",
        ),

        mean_excess_same_fraction=(
            "excess_same_replicate_fraction",
            "mean",
        ),
    )
    .reset_index()
)


mixing_summary.to_csv(
    OUTPUT_DIR
    / "replicate_neighbor_mixing_summary.csv",
    index=False,
)


print(
    "\nReplicate-neighbor mixing summary:"
)


print(
    mixing_summary
)


# ============================================================
# 21. SAVE CELL-LEVEL MIXING INFORMATION
# ============================================================

cell_mixing_table = (
    adata.obs[
        [
            BATCH_KEY,
            "number_of_graph_neighbors",
            "same_replicate_neighbor_fraction",
            "expected_same_replicate_fraction",
            "excess_same_replicate_fraction",
        ]
    ]
    .copy()
)


cell_mixing_table.index.name = (
    "cell_barcode"
)


cell_mixing_table.to_csv(
    OUTPUT_DIR
    / "cell_level_replicate_mixing.csv"
)


# ============================================================
# 22. UMAP COLORED BY LOCAL REPLICATE MIXING
# ============================================================

sc.pl.umap(
    adata,
    color=[
        BATCH_KEY,
        "same_replicate_neighbor_fraction",
        "excess_same_replicate_fraction",
    ],
    size=POINT_SIZE,
    ncols=3,
    frameon=False,
    cmap="viridis",
    show=False,
)


save_current_figure(
    "UMAP_replicate_mixing"
)


# ============================================================
# 23. OPTIONAL UMAP DENSITY BY REPLICATE
# ============================================================

# Density plots can help identify whether one replicate
# disproportionately occupies a particular UMAP region.

try:

    sc.tl.embedding_density(
        adata,
        basis="umap",
        groupby=BATCH_KEY,
    )


    sc.pl.embedding_density(
        adata,
        basis="umap",
        key=f"umap_density_{BATCH_KEY}",
        group="all",
        show=False,
    )


    save_current_figure(
        "UMAP_overall_density"
    )


except Exception as error:

    print(
        "\nEmbedding-density plot was skipped:"
    )

    print(error)


# ============================================================
# 24. SAVE FINAL ANNDATA OBJECT
# ============================================================

adata.write_h5ad(
    OUTPUT_DIR
    / "all_replicates_neighbors_UMAP.h5ad"
)


# ============================================================
# 25. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("Nearest-neighbor graph and UMAP complete")
print("=" * 70)


print(
    f"Cells: "
    f"{adata.n_obs:,}"
)


print(
    f"Genes in PCA object: "
    f"{adata.n_vars:,}"
)


print(
    f"Neighbors requested per cell: "
    f"{N_NEIGHBORS}"
)


print(
    f"Principal components used: "
    f"{N_PCS}"
)


print(
    f"Distance metric: "
    f"{METRIC}"
)


print(
    f"UMAP min_dist: "
    f"{UMAP_MIN_DIST}"
)


print(
    f"UMAP spread: "
    f"{UMAP_SPREAD}"
)


print(
    f"\nResults saved to:\n"
    f"{OUTPUT_DIR.resolve()}"
)