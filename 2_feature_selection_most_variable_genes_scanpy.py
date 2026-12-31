# ============================================================
# COMPLETE HIGHLY VARIABLE GENE SELECTION
#
# 1. Selects 2,000 HVGs separately in each replicate
# 2. Compares HVGs across replicates
# 3. Performs combined batch-aware HVG selection
# 4. Handles missing highly_variable_intersection
# 5. Saves CSV tables, SVG plots and AnnData objects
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
    "qc/all_replicates_QC_raw_counts.h5ad"
)

HVG_DIR = Path(
    "qc/highly_variable_genes"
)

HVG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

N_TOP_GENES = 100

# Your earlier sc.concat() call used:
#
# label="replicate"
#
# Therefore the batch column should be "replicate".
BATCH_KEY = "replicate"

RANDOM_SEED = 42


# ============================================================
# 3. LOAD THE COMBINED POST-QC DATA
# ============================================================

print("=" * 70)
print("Loading combined post-QC raw-count data")
print("=" * 70)

combined = sc.read_h5ad(
    INPUT_FILE
)

print(combined)


# ============================================================
# 4. FIND THE REPLICATE COLUMN
# ============================================================

if BATCH_KEY not in combined.obs.columns:

    if "sample" in combined.obs.columns:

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
            f"{combined.obs.columns.tolist()}"
        )


# Store replicate labels as categorical metadata.
combined.obs[BATCH_KEY] = (
    combined.obs[BATCH_KEY]
    .astype("category")
    .cat.remove_unused_categories()
)


replicate_names = (
    combined.obs[BATCH_KEY]
    .cat.categories
    .tolist()
)


number_of_replicates = len(
    replicate_names
)


print("\nReplicates detected:")

print(replicate_names)


print("\nCells per replicate:")

print(
    combined.obs[BATCH_KEY]
    .value_counts()
    .sort_index()
)


if number_of_replicates < 2:

    raise ValueError(
        "Batch-aware feature selection requires "
        "at least two replicates."
    )


# ============================================================
# 5. PRESERVE RAW COUNTS
# ============================================================

# Seurat v3 HVG selection expects raw counts.

if "counts" not in combined.layers:

    print(
        "\nCreating combined.layers['counts'] "
        "from combined.X."
    )

    combined.layers["counts"] = (
        combined.X.copy()
    )

else:

    print(
        "\nUsing the existing raw-count layer."
    )


# ============================================================
# 6. CHECK WHETHER THE COUNTS ARE INTEGER-LIKE
# ============================================================

counts_matrix = combined.layers["counts"]


if sparse.issparse(counts_matrix):

    observed_values = counts_matrix.data

else:

    observed_values = np.asarray(
        counts_matrix
    ).ravel()


# Sample values if the matrix is very large.
if observed_values.size > 1_000_000:

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    sampled_indices = rng.choice(
        observed_values.size,
        size=1_000_000,
        replace=False,
    )

    observed_values = observed_values[
        sampled_indices
    ]


if np.any(observed_values < 0):

    raise ValueError(
        "Negative values were found in the counts layer."
    )


if not np.allclose(
    observed_values,
    np.round(observed_values),
    atol=1e-6,
):

    raise ValueError(
        "\nThe counts layer contains non-integer-like values.\n"
        "It may already be normalized or log-transformed.\n"
        "Use the original raw-count matrix with "
        "flavor='seurat_v3'."
    )


print(
    "\nThe counts layer contains "
    "non-negative integer-like values."
)


# ============================================================
# 7. SELECT 2,000 HVGs SEPARATELY IN EACH REPLICATE
# ============================================================

print("\n")
print("=" * 70)
print("Per-replicate HVG selection")
print("=" * 70)


# Store the selected genes for every replicate.
hvg_by_replicate = {}


for replicate_name in replicate_names:

    print("\n")
    print("-" * 70)
    print(
        f"Processing {replicate_name}"
    )
    print("-" * 70)

    # --------------------------------------------------------
    # Extract one replicate
    # --------------------------------------------------------

    replicate_adata = combined[
        combined.obs[BATCH_KEY]
        == replicate_name
    ].copy()


    print(replicate_adata)


    print(
        f"Cells: {replicate_adata.n_obs:,}"
    )


    print(
        f"Genes: {replicate_adata.n_vars:,}"
    )


    replicate_n_top = min(
        N_TOP_GENES,
        replicate_adata.n_vars,
    )


    # --------------------------------------------------------
    # Select HVGs in this replicate
    # --------------------------------------------------------

    sc.pp.highly_variable_genes(
        replicate_adata,
        n_top_genes=replicate_n_top,
        flavor="seurat_v3",
        layer="counts",
        subset=False,
        inplace=True,
        check_values=True,
    )


    number_selected = int(
        replicate_adata.var[
            "highly_variable"
        ].sum()
    )


    print(
        f"HVGs selected: "
        f"{number_selected:,}"
    )


    # --------------------------------------------------------
    # Record selected genes
    # --------------------------------------------------------

    selected_genes = (
        replicate_adata.var_names[
            replicate_adata.var[
                "highly_variable"
            ]
        ]
        .astype(str)
        .tolist()
    )


    hvg_by_replicate[
        str(replicate_name)
    ] = set(selected_genes)


    # --------------------------------------------------------
    # Save complete per-replicate statistics
    # --------------------------------------------------------

    statistics_columns = [
        column
        for column in [
            "highly_variable",
            "highly_variable_rank",
            "means",
            "variances",
            "variances_norm",
        ]
        if column
        in replicate_adata.var.columns
    ]


    replicate_statistics = (
        replicate_adata.var[
            statistics_columns
        ]
        .copy()
        .reset_index()
        .rename(
            columns={
                "index": "gene",
            }
        )
    )


    sort_columns = [
        column
        for column in [
            "highly_variable",
            "highly_variable_rank",
        ]
        if column
        in replicate_statistics.columns
    ]


    if sort_columns:

        ascending_values = [
            False
            if column == "highly_variable"
            else True
            for column in sort_columns
        ]

        replicate_statistics = (
            replicate_statistics
            .sort_values(
                by=sort_columns,
                ascending=ascending_values,
            )
        )


    replicate_statistics.to_csv(
        HVG_DIR
        / (
            f"{replicate_name}"
            "_HVG_statistics.csv"
        ),
        index=False,
    )


    # --------------------------------------------------------
    # Save selected gene names
    # --------------------------------------------------------

    pd.DataFrame(
        {
            "gene": selected_genes,
        }
    ).to_csv(
        HVG_DIR
        / (
            f"{replicate_name}"
            f"_top_{number_selected}_HVGs.csv"
        ),
        index=False,
    )


    # --------------------------------------------------------
    # Save the HVG plot as SVG
    # --------------------------------------------------------

    sc.pl.highly_variable_genes(
        replicate_adata,
        show=False,
    )


    figure = plt.gcf()


    figure.savefig(
        HVG_DIR
        / (
            f"{replicate_name}"
            "_highly_variable_genes.svg"
        ),
        format="svg",
        bbox_inches="tight",
    )


    figure.savefig(
        HVG_DIR
        / (
            f"{replicate_name}"
            "_highly_variable_genes.png"
        ),
        format="png",
        dpi=300,
        bbox_inches="tight",
    )


    plt.close(figure)


# ============================================================
# 8. COMPARE REPLICATE-SPECIFIC HVGs
# ============================================================

print("\n")
print("=" * 70)
print("Comparing replicate-specific HVGs")
print("=" * 70)


all_replicate_hvgs = sorted(
    set().union(
        *hvg_by_replicate.values()
    )
)


hvg_comparison = pd.DataFrame(
    index=all_replicate_hvgs
)


for replicate_name in replicate_names:

    replicate_name_string = str(
        replicate_name
    )

    hvg_comparison[
        f"HVG_{replicate_name_string}"
    ] = (
        hvg_comparison.index.isin(
            hvg_by_replicate[
                replicate_name_string
            ]
        )
    )


replicate_hvg_columns = [
    column
    for column in hvg_comparison.columns
    if column.startswith("HVG_")
]


# Number of replicates supporting each gene.
hvg_comparison[
    "highly_variable_nbatches"
] = (
    hvg_comparison[
        replicate_hvg_columns
    ]
    .sum(axis=1)
)


# Genes selected in all replicates.
hvg_comparison[
    "highly_variable_intersection"
] = (
    hvg_comparison[
        "highly_variable_nbatches"
    ]
    == number_of_replicates
)


hvg_comparison = (
    hvg_comparison
    .sort_values(
        by="highly_variable_nbatches",
        ascending=False,
    )
    .reset_index()
    .rename(
        columns={
            "index": "gene",
        }
    )
)


hvg_comparison.to_csv(
    HVG_DIR
    / "HVG_comparison_across_replicates.csv",
    index=False,
)


print(
    "\nReplicate-specific HVG overlap:"
)


for support_number in range(
    1,
    number_of_replicates + 1,
):

    number_of_genes = int(
        (
            hvg_comparison[
                "highly_variable_nbatches"
            ]
            == support_number
        ).sum()
    )

    print(
        f"Selected in exactly "
        f"{support_number} replicate(s): "
        f"{number_of_genes:,}"
    )


manual_intersection_number = int(
    hvg_comparison[
        "highly_variable_intersection"
    ].sum()
)


print(
    "\nSelected separately in all replicates:",
    f"{manual_intersection_number:,}",
)


# ============================================================
# 9. COMBINED BATCH-AWARE HVG SELECTION
# ============================================================

print("\n")
print("=" * 70)
print("Combined batch-aware HVG selection")
print("=" * 70)


combined_n_top = min(
    N_TOP_GENES,
    combined.n_vars,
)


sc.pp.highly_variable_genes(
    combined,
    n_top_genes=combined_n_top,
    flavor="seurat_v3",
    layer="counts",
    batch_key=BATCH_KEY,
    subset=False,
    inplace=True,
    check_values=True,
)


print(
    "\nScanpy version:",
    sc.__version__,
)


print(
    "\nHVG-related columns created by Scanpy:"
)


print(
    [
        column
        for column in combined.var.columns
        if (
            "highly_variable" in column
            or column in {
                "means",
                "variances",
                "variances_norm",
            }
        )
    ]
)


# ============================================================
# 10. VERSION-SAFE BATCH SUPPORT COLUMNS
# ============================================================

# Some Scanpy versions may not create:
#
# highly_variable_nbatches
# highly_variable_intersection
#
# We reconstruct them from the per-replicate results if needed.


# Calculate manual batch support for every gene.
manual_batch_support = pd.Series(
    0,
    index=combined.var_names.astype(str),
    dtype=int,
)


for replicate_name in replicate_names:

    replicate_gene_set = (
        hvg_by_replicate[
            str(replicate_name)
        ]
    )

    manual_batch_support += (
        manual_batch_support.index.isin(
            replicate_gene_set
        ).astype(int)
    )


if (
    "highly_variable_nbatches"
    not in combined.var.columns
):

    print(
        "\nScanpy did not create "
        "'highly_variable_nbatches'."
    )

    print(
        "Reconstructing it from the "
        "per-replicate HVG results."
    )

    combined.var[
        "highly_variable_nbatches"
    ] = manual_batch_support.reindex(
        combined.var_names.astype(str)
    ).to_numpy()


if (
    "highly_variable_intersection"
    not in combined.var.columns
):

    print(
        "\nScanpy did not create "
        "'highly_variable_intersection'."
    )

    print(
        "Reconstructing it from "
        "'highly_variable_nbatches'."
    )

    combined.var[
        "highly_variable_intersection"
    ] = (
        combined.var[
            "highly_variable_nbatches"
        ]
        == number_of_replicates
    )


# ============================================================
# 11. SUMMARIZE FINAL BATCH-AWARE RESULTS
# ============================================================

final_number_selected = int(
    combined.var[
        "highly_variable"
    ].sum()
)


number_in_intersection = int(
    combined.var[
        "highly_variable_intersection"
    ].sum()
)


print(
    "\nFinal batch-aware HVGs:",
    f"{final_number_selected:,}",
)


print(
    "\nGenes selected separately "
    "in all replicates:",
    f"{number_in_intersection:,}",
)


print(
    "\nReplicate support among the "
    "final selected genes:"
)


print(
    combined.var.loc[
        combined.var[
            "highly_variable"
        ],
        "highly_variable_nbatches",
    ]
    .value_counts()
    .sort_index()
)


# ============================================================
# 12. CALCULATE APPROXIMATE PERCENTILE
# ============================================================

total_genes_considered = (
    combined.n_vars
)


selected_percentage = (
    100
    * final_number_selected
    / total_genes_considered
)


approximate_percentile = (
    100
    - selected_percentage
)


print(
    "\nTotal genes considered:",
    f"{total_genes_considered:,}",
)


print(
    f"Top {final_number_selected:,} genes "
    f"represent the top "
    f"{selected_percentage:.2f}%."
)


print(
    f"Approximate ranking cutoff: "
    f"{approximate_percentile:.2f}th "
    f"percentile or higher."
)


# ============================================================
# 13. SAVE ALL BATCH-AWARE STATISTICS
# ============================================================

batch_statistics_columns = [
    column
    for column in [
        "highly_variable",
        "highly_variable_rank",
        "highly_variable_nbatches",
        "highly_variable_intersection",
        "means",
        "variances",
        "variances_norm",
    ]
    if column in combined.var.columns
]


batch_aware_statistics = (
    combined.var[
        batch_statistics_columns
    ]
    .copy()
    .reset_index()
    .rename(
        columns={
            "index": "gene",
        }
    )
)


sort_columns = [
    column
    for column in [
        "highly_variable",
        "highly_variable_nbatches",
        "highly_variable_rank",
    ]
    if column
    in batch_aware_statistics.columns
]


ascending_values = [
    False
    if column
    in {
        "highly_variable",
        "highly_variable_nbatches",
    }
    else True
    for column in sort_columns
]


batch_aware_statistics = (
    batch_aware_statistics
    .sort_values(
        by=sort_columns,
        ascending=ascending_values,
    )
)


batch_aware_statistics.to_csv(
    HVG_DIR
    / "batch_aware_HVG_statistics.csv",
    index=False,
)


# ============================================================
# 14. SAVE ONLY THE FINAL 2,000 GENES
# ============================================================

final_hvg_columns = [
    column
    for column in [
        "highly_variable_rank",
        "highly_variable_nbatches",
        "highly_variable_intersection",
        "means",
        "variances",
        "variances_norm",
    ]
    if column in combined.var.columns
]


final_hvg_table = (
    combined.var.loc[
        combined.var[
            "highly_variable"
        ],
        final_hvg_columns,
    ]
    .copy()
    .reset_index()
    .rename(
        columns={
            "index": "gene",
        }
    )
)


final_sort_columns = [
    column
    for column in [
        "highly_variable_rank",
        "highly_variable_nbatches",
    ]
    if column
    in final_hvg_table.columns
]


final_sort_ascending = [
    True
    if column == "highly_variable_rank"
    else False
    for column in final_sort_columns
]


if final_sort_columns:

    final_hvg_table = (
        final_hvg_table
        .sort_values(
            by=final_sort_columns,
            ascending=final_sort_ascending,
        )
    )


final_hvg_table.to_csv(
    HVG_DIR
    / (
        f"batch_aware_top_"
        f"{final_number_selected}_HVGs.csv"
    ),
    index=False,
)


# ============================================================
# 15. PLOT FINAL BATCH-AWARE HVG SELECTION
# ============================================================

sc.pl.highly_variable_genes(
    combined,
    show=False,
)


figure = plt.gcf()


figure.savefig(
    HVG_DIR
    / "batch_aware_highly_variable_genes.svg",
    format="svg",
    bbox_inches="tight",
)


figure.savefig(
    HVG_DIR
    / "batch_aware_highly_variable_genes.png",
    format="png",
    dpi=300,
    bbox_inches="tight",
)


plt.close(figure)


# ============================================================
# 16. SAVE FULL OBJECT WITH HVG ANNOTATIONS
# ============================================================

# This object still contains every gene.
#
# The selected genes are identified by:
#
# combined.var["highly_variable"]

combined.write_h5ad(
    HVG_DIR
    / "all_replicates_with_HVG_annotations.h5ad"
)


# ============================================================
# 17. SAVE AN HVG-ONLY RAW-COUNT OBJECT
# ============================================================

combined_hvg_raw = combined[
    :,
    combined.var[
        "highly_variable"
    ],
].copy()


combined_hvg_raw.write_h5ad(
    HVG_DIR
    / (
        f"all_replicates_top_"
        f"{final_number_selected}_"
        f"HVG_raw_counts.h5ad"
    )
)


print(
    "\nHVG-only raw-count object:"
)


print(
    combined_hvg_raw
)


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("HVG selection complete")
print("=" * 70)


print(
    f"Replicates analyzed: "
    f"{number_of_replicates}"
)


print(
    f"Genes considered: "
    f"{total_genes_considered:,}"
)


print(
    f"Final batch-aware HVGs: "
    f"{final_number_selected:,}"
)


print(
    f"Selected proportion: "
    f"{selected_percentage:.2f}%"
)


print(
    f"Approximate ranking cutoff: "
    f"{approximate_percentile:.2f}th "
    f"percentile or higher"
)


print(
    f"Genes selected separately "
    f"in all replicates: "
    f"{number_in_intersection:,}"
)


print(
    f"\nOutputs saved to:\n"
    f"{HVG_DIR.resolve()}"
)