# ============================================================
# DIMENSIONALITY REDUCTION USING PCA
#
# Input:
# qc/highly_variable_genes/
#     all_replicates_with_HVG_annotations.h5ad
#
# Outputs:
# qc/dimensionality_reduction/
# ============================================================


# ============================================================
# 1. IMPORT PACKAGES
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc


# ============================================================
# 2. SETTINGS
# ============================================================

INPUT_FILE = Path(
    "qc/highly_variable_genes/"
    "all_replicates_with_HVG_annotations.h5ad"
)

PCA_DIR = Path(
    "qc/dimensionality_reduction"
)

PCA_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# Maximum number of principal components.
MAX_PCS = 50

# Random seed for reproducibility.
RANDOM_SEED = 42

# Replicate metadata column.
BATCH_KEY = "replicate"

# Save both PNG and SVG figures.
SAVE_SVG = True


# ============================================================
# 3. FIGURE-SAVING FUNCTION
# ============================================================

def save_current_figure(
    filename,
    dpi=300,
):

    figure = plt.gcf()

    # Save publication-quality PNG.
    figure.savefig(
        PCA_DIR / f"{filename}.png",
        format="png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    # Save vector SVG.
    if SAVE_SVG:

        figure.savefig(
            PCA_DIR / f"{filename}.svg",
            format="svg",
            bbox_inches="tight",
            facecolor="white",
        )

    plt.close(figure)


# ============================================================
# 4. LOAD THE HVG-ANNOTATED RAW-COUNT OBJECT
# ============================================================

print("=" * 70)
print("Loading HVG-annotated data")
print("=" * 70)

adata = sc.read_h5ad(
    INPUT_FILE
)

print(adata)


# ============================================================
# 5. IDENTIFY THE REPLICATE COLUMN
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
# 6. CONFIRM THAT HVGs ARE PRESENT
# ============================================================

if "highly_variable" not in adata.var.columns:

    raise KeyError(
        "\nThe AnnData object does not contain "
        "adata.var['highly_variable'].\n"
        "Run the batch-aware HVG-selection code first."
    )


number_of_hvgs = int(
    adata.var[
        "highly_variable"
    ].sum()
)


print(
    "\nHighly variable genes available:",
    f"{number_of_hvgs:,}",
)


if number_of_hvgs < 2:

    raise ValueError(
        "Fewer than two highly variable genes "
        "were found."
    )


# ============================================================
# 7. CREATE A SEPARATE DIAGNOSTIC COPY
# ============================================================

# Do not normalize or scale the original raw-count object.

diagnostic = adata.copy()


# If a protected count layer exists, ensure X starts from it.
if "counts" in diagnostic.layers:

    print(
        "\nRestoring raw counts from "
        "diagnostic.layers['counts']."
    )

    diagnostic.X = (
        diagnostic.layers[
            "counts"
        ].copy()
    )

else:

    print(
        "\nNo counts layer was found."
        "\nAssuming diagnostic.X contains raw counts."
    )

    diagnostic.layers[
        "counts"
    ] = diagnostic.X.copy()


# ============================================================
# 8. LIBRARY-SIZE NORMALIZATION
# ============================================================

print("\nNormalizing total counts per cell...")


sc.pp.normalize_total(
    diagnostic,
    target_sum=1e4,
)


# ============================================================
# 9. LOG TRANSFORMATION
# ============================================================

print(
    "Applying log(1+x) transformation..."
)


sc.pp.log1p(
    diagnostic
)


# Preserve normalized, log-transformed expression for
# later gene-expression plotting.
#
# diagnostic.raw contains all genes, not only the HVGs.
diagnostic.raw = (
    diagnostic.copy()
)


# ============================================================
# 10. RESTRICT THE PCA OBJECT TO THE SELECTED HVGs
# ============================================================

adata_pca = diagnostic[
    :,
    diagnostic.var[
        "highly_variable"
    ],
].copy()


print("\nHVG-only PCA object:")

print(adata_pca)


print(
    f"\nCells: {adata_pca.n_obs:,}"
)


print(
    f"Genes used for PCA: "
    f"{adata_pca.n_vars:,}"
)


# ============================================================
# 11. SCALE THE HIGHLY VARIABLE GENES
# ============================================================

# Scaling gives each selected gene approximately:
#
# mean = 0
# variance = 1
#
# max_value=10 limits the influence of extreme values.

print(
    "\nScaling highly variable genes..."
)


sc.pp.scale(
    adata_pca,
    zero_center=True,
    max_value=10,
)


# ============================================================
# 12. DETERMINE THE ALLOWED NUMBER OF PCs
# ============================================================

# PCA requires:
#
# n_comps < min(number of cells, number of genes)

maximum_allowed_pcs = min(
    adata_pca.n_obs - 1,
    adata_pca.n_vars - 1,
)


N_PCS = min(
    MAX_PCS,
    maximum_allowed_pcs,
)


if N_PCS < 4:

    raise ValueError(
        "At least four principal components "
        "are required for the planned PCA plots."
    )


print(
    f"\nCalculating {N_PCS} "
    "principal components."
)


# ============================================================
# 13. RUN PCA
# ============================================================

# sc.pp.pca() is the current preprocessing API.
#
# sc.tl.pca() also works in many Scanpy versions.

sc.pp.pca(
    adata_pca,
    n_comps=N_PCS,
    zero_center=True,
    svd_solver="arpack",
    random_state=RANDOM_SEED,
)


print("\nPCA complete.")


print(
    "\nPCA coordinates shape:",
    adata_pca.obsm[
        "X_pca"
    ].shape,
)


print(
    "PCA loadings shape:",
    adata_pca.varm[
        "PCs"
    ].shape,
)


# ============================================================
# 14. SAVE EXPLAINED-VARIANCE INFORMATION
# ============================================================

variance_ratio = (
    adata_pca.uns[
        "pca"
    ][
        "variance_ratio"
    ]
)


variance = (
    adata_pca.uns[
        "pca"
    ][
        "variance"
    ]
)


cumulative_variance = np.cumsum(
    variance_ratio
)


pca_variance_table = pd.DataFrame(
    {
        "principal_component": np.arange(
            1,
            len(variance_ratio) + 1,
        ),

        "variance": variance,

        "variance_ratio": variance_ratio,

        "variance_percent": (
            100 * variance_ratio
        ),

        "cumulative_variance_ratio": (
            cumulative_variance
        ),

        "cumulative_variance_percent": (
            100 * cumulative_variance
        ),
    }
)


pca_variance_table.to_csv(
    PCA_DIR
    / "PCA_explained_variance.csv",
    index=False,
)


print(
    "\nExplained variance of the "
    "first 10 PCs:"
)


print(
    pca_variance_table.head(10)
)


# ============================================================
# 15. PRINT PCS NEEDED FOR SELECTED CUMULATIVE LEVELS
# ============================================================

for target in [
    0.50,
    0.70,
    0.80,
    0.90,
]:

    if (
        cumulative_variance[-1]
        >= target
    ):

        pcs_needed = int(
            np.searchsorted(
                cumulative_variance,
                target,
            )
            + 1
        )

        print(
            f"PCs required to explain "
            f"{100 * target:.0f}% variance: "
            f"{pcs_needed}"
        )

    else:

        print(
            f"{100 * target:.0f}% cumulative variance "
            f"was not reached within "
            f"{N_PCS} PCs."
        )


# ============================================================
# 16. SCANPY PCA VARIANCE-RATIO PLOT
# ============================================================

sc.pl.pca_variance_ratio(
    adata_pca,
    n_pcs=N_PCS,
    log=True,
    show=False,
)


save_current_figure(
    "PCA_variance_ratio_log"
)


# ============================================================
# 17. LINEAR-SCALE PCA VARIANCE-RATIO PLOT
# ============================================================

sc.pl.pca_variance_ratio(
    adata_pca,
    n_pcs=N_PCS,
    log=False,
    show=False,
)


save_current_figure(
    "PCA_variance_ratio_linear"
)


# ============================================================
# 18. CUMULATIVE EXPLAINED-VARIANCE PLOT
# ============================================================

figure, axis = plt.subplots(
    figsize=(8, 5)
)


axis.plot(
    np.arange(
        1,
        N_PCS + 1,
    ),
    100 * cumulative_variance,
    marker="o",
    markersize=3,
    linewidth=1.5,
)


axis.set_xlabel(
    "Number of principal components"
)


axis.set_ylabel(
    "Cumulative variance explained (%)"
)


axis.set_title(
    "Cumulative PCA variance explained"
)


axis.grid(
    alpha=0.25
)


figure.tight_layout()


figure.savefig(
    PCA_DIR
    / "PCA_cumulative_variance.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)


if SAVE_SVG:

    figure.savefig(
        PCA_DIR
        / "PCA_cumulative_variance.svg",
        bbox_inches="tight",
        facecolor="white",
    )


plt.close(figure)


# ============================================================
# 19. PCA PLOTS COLORED BY REPLICATE AND MT PERCENT
# ============================================================

# These four panels show:
#
# 1. PC1 versus PC2 colored by replicate
# 2. PC3 versus PC4 colored by replicate
# 3. PC1 versus PC2 colored by MT percentage
# 4. PC3 versus PC4 colored by MT percentage

if "pct_counts_mt" in adata_pca.obs.columns:

    pca_colors = [
        BATCH_KEY,
        BATCH_KEY,
        "pct_counts_mt",
        "pct_counts_mt",
    ]


    pca_dimensions = [
        (0, 1),
        (2, 3),
        (0, 1),
        (2, 3),
    ]


else:

    print(
        "\nWarning: pct_counts_mt was not found."
        "\nCreating replicate-only PCA plots."
    )


    pca_colors = [
        BATCH_KEY,
        BATCH_KEY,
    ]


    pca_dimensions = [
        (0, 1),
        (2, 3),
    ]


sc.pl.pca(
    adata_pca,
    color=pca_colors,
    dimensions=pca_dimensions,
    ncols=2,
    size=10,
    annotate_var_explained=True,
    show=False,
)


save_current_figure(
    "PCA_replicate_and_mitochondrial"
)


# ============================================================
# 20. PCA PLOTS COLORED BY ADDITIONAL QC METRICS
# ============================================================

additional_qc_colors = [
    column
    for column in [
        BATCH_KEY,
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
    ]
    if column in adata_pca.obs.columns
]


if additional_qc_colors:

    sc.pl.pca(
        adata_pca,
        color=additional_qc_colors,
        dimensions=[
            (0, 1),
        ],
        ncols=2,
        size=10,
        annotate_var_explained=True,
        show=False,
    )


    save_current_figure(
        "PCA_PC1_PC2_QC_metrics"
    )


# ============================================================
# 21. PLOT PC3 VERSUS PC4 FOR ADDITIONAL QC METRICS
# ============================================================

if additional_qc_colors:

    sc.pl.pca(
        adata_pca,
        color=additional_qc_colors,
        dimensions=[
            (2, 3),
        ],
        ncols=2,
        size=10,
        annotate_var_explained=True,
        show=False,
    )


    save_current_figure(
        "PCA_PC3_PC4_QC_metrics"
    )


# ============================================================
# 22. SAVE PCA COORDINATES FOR EVERY CELL
# ============================================================

pca_coordinate_columns = [
    f"PC{index}"
    for index in range(
        1,
        N_PCS + 1,
    )
]


pca_coordinates = pd.DataFrame(
    adata_pca.obsm[
        "X_pca"
    ],
    index=adata_pca.obs_names,
    columns=pca_coordinate_columns,
)


# Add useful cell metadata.
metadata_columns = [
    column
    for column in [
        BATCH_KEY,
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "doublet_score",
    ]
    if column in adata_pca.obs.columns
]


for column in metadata_columns:

    pca_coordinates[
        column
    ] = (
        adata_pca.obs[
            column
        ]
        .reindex(
            pca_coordinates.index
        )
        .to_numpy()
    )


pca_coordinates.index.name = (
    "cell_barcode"
)


pca_coordinates.to_csv(
    PCA_DIR
    / "PCA_cell_coordinates.csv"
)


# ============================================================
# 23. SAVE GENE LOADINGS FOR EVERY PC
# ============================================================

pca_loadings = pd.DataFrame(
    adata_pca.varm[
        "PCs"
    ],
    index=adata_pca.var_names,
    columns=pca_coordinate_columns,
)


pca_loadings.index.name = "gene"


pca_loadings.to_csv(
    PCA_DIR
    / "PCA_gene_loadings.csv"
)


# ============================================================
# 24. SAVE TOP POSITIVE AND NEGATIVE GENES FOR EACH PC
# ============================================================

top_loading_records = []


for pc_name in pca_loadings.columns:

    pc_loadings = pca_loadings[
        pc_name
    ]


    top_positive = (
        pc_loadings
        .nlargest(20)
    )


    top_negative = (
        pc_loadings
        .nsmallest(20)
    )


    for rank, (
        gene,
        loading,
    ) in enumerate(
        top_positive.items(),
        start=1,
    ):

        top_loading_records.append(
            {
                "principal_component": pc_name,
                "direction": "positive",
                "rank": rank,
                "gene": gene,
                "loading": loading,
            }
        )


    for rank, (
        gene,
        loading,
    ) in enumerate(
        top_negative.items(),
        start=1,
    ):

        top_loading_records.append(
            {
                "principal_component": pc_name,
                "direction": "negative",
                "rank": rank,
                "gene": gene,
                "loading": loading,
            }
        )


top_loading_table = pd.DataFrame(
    top_loading_records
)


top_loading_table.to_csv(
    PCA_DIR
    / "PCA_top_gene_loadings.csv",
    index=False,
)


# ============================================================
# 25. PLOT LOADINGS FOR THE FIRST FOUR PCS
# ============================================================

sc.pl.pca_loadings(
    adata_pca,
    components="1,2,3,4",
    show=False,
)


save_current_figure(
    "PCA_gene_loadings_PC1_to_PC4"
)


# ============================================================
# 26. SAVE THE PCA ANNDATA OBJECT
# ============================================================

adata_pca.write_h5ad(
    PCA_DIR
    / "all_replicates_HVG_normalized_PCA.h5ad"
)


# ============================================================
# 27. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("PCA dimensionality reduction complete")
print("=" * 70)


print(
    f"Cells analyzed: "
    f"{adata_pca.n_obs:,}"
)


print(
    f"HVGs used: "
    f"{adata_pca.n_vars:,}"
)


print(
    f"Principal components calculated: "
    f"{N_PCS}"
)


print(
    "\nVariance explained by first five PCs:"
)


for index in range(
    min(
        5,
        N_PCS,
    )
):

    print(
        f"PC{index + 1}: "
        f"{100 * variance_ratio[index]:.2f}%"
    )


print(
    f"\nResults saved to:\n"
    f"{PCA_DIR.resolve()}"
)