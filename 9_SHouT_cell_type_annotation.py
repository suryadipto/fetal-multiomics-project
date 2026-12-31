# ============================================================
# COMPLETE SHOUT-STYLE CELL-TYPE ANNOTATION PIPELINE
# Human cochlea — three gestational-week-18 replicates
# ============================================================

from collections import OrderedDict
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from scipy import sparse
from sklearn.mixture import GaussianMixture


# ============================================================
# 1. INPUT SETTINGS — CHANGE THESE
# ============================================================

# Choose:
#   "combined"   = you already have one combined .h5ad file
#   "replicates" = you have three separate .h5ad files
INPUT_MODE = "combined"

# ------------------------------------------------------------
# OPTION A: one combined AnnData file
# ------------------------------------------------------------

COMBINED_H5AD = Path(
    "C:\\Users\\Dabdoub Lab\\Documents\\GitHub\\fetal-multiomics-project-personal-github\\qc\\all_replicates_postQC_diagnostic.h5ad"
)

# The combined object should contain a column such as:
# adata.obs["sample"] = Replicate_1, Replicate_2, Replicate_3


# ------------------------------------------------------------
# OPTION B: three separate replicate files
# ------------------------------------------------------------

REPLICATE_H5ADS = OrderedDict(
    {
        "Replicate_1": Path("replicate_1_preprocessed.h5ad"),
        "Replicate_2": Path("replicate_2_preprocessed.h5ad"),
        "Replicate_3": Path("replicate_3_preprocessed.h5ad"),
    }
)


# Name of the replicate column
SAMPLE_KEY = "replicate"

# Set this to True only when the input .X contains raw counts.
#
# If your objects have already been normalized with:
#
# sc.pp.normalize_total(adata)
# sc.pp.log1p(adata)
#
# leave this as False.
NORMALIZE_FROM_RAW_COUNTS = False

# Expression source used for annotation.
#
# The code automatically uses adata.raw when available because it
# usually contains normalized expression for all genes.
#
# If adata.raw contains raw integer counts, set USE_RAW=False.
USE_RAW = None       # None = determine automatically
EXPRESSION_LAYER = None
# Example:
# USE_RAW = False
# EXPRESSION_LAYER = "log1p"

OUTPUT_DIRECTORY = Path(
    "week18_SHOUT_cell_type_annotation"
)

OUTPUT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

RANDOM_STATE = 42


# ============================================================
# 2. LOAD OR CREATE adata
# ============================================================

if INPUT_MODE == "combined":

    if not COMBINED_H5AD.exists():
        raise FileNotFoundError(
            "\nCombined AnnData file was not found:\n"
            f"{COMBINED_H5AD.resolve()}\n\n"
            "Change COMBINED_H5AD to the correct filename."
        )

    adata = sc.read_h5ad(COMBINED_H5AD)

    if SAMPLE_KEY not in adata.obs.columns:
        raise KeyError(
            f"\nThe combined AnnData object does not contain "
            f"adata.obs['{SAMPLE_KEY}'].\n\n"
            f"Available columns are:\n"
            f"{list(adata.obs.columns)}\n\n"
            "Set SAMPLE_KEY to the correct replicate column."
        )

elif INPUT_MODE == "replicates":

    replicate_objects = []

    for sample_name, file_path in REPLICATE_H5ADS.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"\nFile not found for {sample_name}:\n"
                f"{file_path.resolve()}\n\n"
                "Correct the path in REPLICATE_H5ADS."
            )

        replicate = sc.read_h5ad(file_path)

        replicate.obs[SAMPLE_KEY] = sample_name

        replicate.obs_names = [
            f"{sample_name}_{barcode}"
            for barcode in replicate.obs_names
        ]

        replicate_objects.append(replicate)

        print(
            f"Loaded {sample_name}: "
            f"{replicate.n_obs:,} cells × "
            f"{replicate.n_vars:,} genes"
        )

    adata = ad.concat(
        replicate_objects,
        join="outer",
        merge="same",
        fill_value=0,
    )

else:
    raise ValueError(
        "INPUT_MODE must be either 'combined' or 'replicates'."
    )


adata.obs_names_make_unique()
adata.var_names_make_unique()

adata.obs[SAMPLE_KEY] = (
    adata.obs[SAMPLE_KEY]
    .astype(str)
    .astype("category")
)

print("\nCombined week-18 dataset:")
print(adata)
print("\nCells per replicate:")
print(adata.obs[SAMPLE_KEY].value_counts())


# ============================================================
# 3. OPTIONAL NORMALIZATION
# ============================================================

if NORMALIZE_FROM_RAW_COUNTS:

    print("\nNormalizing raw counts...")

    # Preserve integer counts.
    adata.layers["counts"] = adata.X.copy()

    sc.pp.normalize_total(
        adata,
        target_sum=1e4,
    )

    sc.pp.log1p(adata)

    # Store normalized expression for all genes.
    adata.raw = adata

    print("Normalization completed.")


# Determine whether adata.raw should be used.
if USE_RAW is None:
    USE_RAW = (
        adata.raw is not None
        and EXPRESSION_LAYER is None
    )

if USE_RAW:
    print("\nAnnotation will use adata.raw.")
elif EXPRESSION_LAYER is not None:
    print(
        f"\nAnnotation will use "
        f"adata.layers['{EXPRESSION_LAYER}']."
    )
else:
    print("\nAnnotation will use adata.X.")


# ============================================================
# 4. WEEK-18 COCHLEAR MARKER DICTIONARY
# ============================================================

EAR_CELL_TYPE_MARKERS = OrderedDict(
    {
        "Inner hair-cell biased": [
            "TBX2",
            "OTOF",
            "SLC17A8",
            "CALB2",
            "CABP2",
        ],

        "Outer hair-cell biased": [
            "SLC26A5",
            "KCNQ4",
            "INSM1",
            "BCL11B",
        ],

        "Developing hair cells": [
            "ATOH1",
            "POU4F3",
            "GFI1",
            "MYO7A",
            "GPX2",
        ],

        "General hair cells": [
            "POU4F3",
            "MYO7A",
            "GFI1",
            "OTOF",
            "ESPN",
            "CIB3",
        ],

        "Prosensory cells": [
            "SOX2",
            "JAG1",
            "LGR5",
            "LFNG",
            "HES1",
            "CDKN1B",
        ],

        "Pillar/Deiters-like supporting": [
            "FGFR3",
            "PROX1",
            "S100A1",
            "GJB2",
            "GJB6",
        ],

        "Inner phalangeal/border-like": [
            "SLC1A3",
            "S100A6",
            "FABP7",
            "SOX2",
        ],

        "Spiral ganglion neurons": [
            "TUBB3",
            "SNAP25",
            "STMN2",
            "NEFL",
            "NEFM",
            "PRPH",
            "ISL1",
        ],

        "Schwann cells": [
            "SOX10",
            "MPZ",
            "PMP22",
            "PLP1",
            "S100B",
        ],

        "Fibroblast/fibrocyte": [
            "COL1A1",
            "COL1A2",
            "COL3A1",
            "DCN",
            "LUM",
            "COL6A1",
            "PDGFRA",
            "COCH",
            "OTOS",
        ],

        "Endothelial cells": [
            "PECAM1",
            "VWF",
            "EMCN",
            "KDR",
            "ESAM",
            "CLDN5",
            "RAMP2",
        ],

        "Pericytes": [
            "RGS5",
            "PDGFRB",
            "CSPG4",
            "MCAM",
            "DES",
        ],

        "Vascular smooth muscle": [
            "ACTA2",
            "TAGLN",
            "MYL9",
            "MYH11",
            "CNN1",
        ],

        "Macrophages": [
            "PTPRC",
            "TYROBP",
            "LST1",
            "AIF1",
            "FCER1G",
            "C1QA",
            "C1QB",
            "C1QC",
        ],

        "T/NK cells": [
            "PTPRC",
            "CD3D",
            "CD3E",
            "TRBC1",
            "NKG7",
            "GNLY",
        ],

        "Strial intermediate-like": [
            "KCNJ10",
            "MITF",
            "PMEL",
            "DCT",
            "MLANA",
        ],

        "Strial marginal-like": [
            "KCNQ1",
            "KCNE1",
            "SLC12A2",
            "ATP1B1",
        ],

        "Strial basal-like": [
            "CLDN11",
            "TJP1",
        ],

        "Erythroid": [
            "HBA1",
            "HBA2",
            "HBB",
            "ALAS2",
            "GYPA",
        ],
    }
)

# Cycling is a state, not an exclusive cell identity.
CYCLING_MARKERS = [
    "MKI67",
    "TOP2A",
    "CENPF",
    "UBE2C",
    "TYMS",
    "PCNA",
]


# ============================================================
# 5. STANDARDIZE GENE NAMES
# ============================================================

def uppercase_gene_names(adata):

    if USE_RAW:
        gene_names = pd.Index(
            adata.raw.var_names.astype(str).str.upper()
        )
    else:
        gene_names = pd.Index(
            adata.var_names.astype(str).str.upper()
        )

    return gene_names


def find_actual_gene_names(adata, requested_genes):

    if USE_RAW:
        original_names = pd.Index(
            adata.raw.var_names.astype(str)
        )
    else:
        original_names = pd.Index(
            adata.var_names.astype(str)
        )

    uppercase_to_original = {}

    for gene in original_names:
        uppercase_to_original.setdefault(
            gene.upper(),
            gene,
        )

    present = []
    missing = []

    for requested_gene in requested_genes:
        requested_upper = requested_gene.upper()

        if requested_upper in uppercase_to_original:
            present.append(
                uppercase_to_original[requested_upper]
            )
        else:
            missing.append(requested_gene)

    return present, missing


# ============================================================
# 6. EXTRACT MARKER EXPRESSION
# ============================================================

def extract_marker_expression(
    adata_subset,
    marker_dictionary,
):

    requested_genes = list(
        dict.fromkeys(
            gene
            for marker_list in marker_dictionary.values()
            for gene in marker_list
        )
    )

    actual_genes, missing_genes = find_actual_gene_names(
        adata_subset,
        requested_genes,
    )

    if len(actual_genes) == 0:
        raise ValueError(
            "None of the cochlear marker genes were found.\n"
            "Check whether adata.var_names contains gene symbols."
        )

    if USE_RAW:

        matrix = adata_subset.raw[:, actual_genes].X

    elif EXPRESSION_LAYER is not None:

        if EXPRESSION_LAYER not in adata_subset.layers:
            raise KeyError(
                f"Layer '{EXPRESSION_LAYER}' was not found.\n"
                f"Available layers: "
                f"{list(adata_subset.layers.keys())}"
            )

        matrix = adata_subset[:, actual_genes].layers[
            EXPRESSION_LAYER
        ]

    else:

        matrix = adata_subset[:, actual_genes].X

    if sparse.issparse(matrix):
        matrix = matrix.toarray()

    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    # Use uppercase symbols consistently in the annotation code.
    column_names = [
        gene.upper()
        for gene in actual_genes
    ]

    expression = pd.DataFrame(
        matrix,
        index=pd.RangeIndex(adata_subset.n_obs),
        columns=column_names,
    )

    # Remove accidental duplicate gene-symbol columns.
    expression = expression.T.groupby(
        level=0
    ).mean().T

    return expression, missing_genes


# ============================================================
# 7. FIT THE SHOUT TWO-COMPONENT GMM
# ============================================================

def fit_shout_gmm(
    values,
    z_value=1.96,
    minimum_cells=30,
    minimum_positive_cells=3,
    random_state=42,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]

    if len(finite_values) < minimum_cells:
        return None

    if np.unique(finite_values).size < 2:
        return None

    model = GaussianMixture(
        n_components=2,
        covariance_type="full",
        n_init=10,
        reg_covar=1e-6,
        random_state=random_state,
    )

    model.fit(
        finite_values.reshape(-1, 1)
    )

    component_means = model.means_.reshape(-1)

    component_variances = (
        np.asarray(model.covariances_)
        .reshape(2, -1)[:, 0]
    )

    component_sds = np.sqrt(
        component_variances
    )

    order = np.argsort(component_means)

    low_component = order[0]
    high_component = order[1]

    mu_low = float(
        component_means[low_component]
    )

    sigma_low = float(
        component_sds[low_component]
    )

    mu_high = float(
        component_means[high_component]
    )

    sigma_high = float(
        component_sds[high_component]
    )

    low_component_upper = (
        mu_low + z_value * sigma_low
    )

    high_component_lower = (
        mu_high - z_value * sigma_high
    )

    # Original SHouT good-split condition
    good_split = (
        low_component_upper
        <
        high_component_lower
    )

    # Original SHouT positive-cell threshold
    threshold = high_component_lower

    positive_mask = (
        np.isfinite(values)
        &
        (values >= threshold)
    )

    number_positive = int(
        positive_mask.sum()
    )

    if number_positive < minimum_positive_cells:
        good_split = False

    if number_positive >= len(values):
        good_split = False

    pooled_sd = np.sqrt(
        sigma_low**2
        +
        sigma_high**2
    )

    separation = (
        (mu_high - mu_low)
        /
        max(pooled_sd, 1e-8)
    )

    return {
        "good_split": bool(good_split),
        "threshold": float(threshold),
        "mu_low": mu_low,
        "sigma_low": sigma_low,
        "mu_high": mu_high,
        "sigma_high": sigma_high,
        "interval_gap": float(
            high_component_lower
            -
            low_component_upper
        ),
        "separation": float(separation),
        "number_positive": number_positive,
    }


# ============================================================
# 8. ANNOTATE ONE REPLICATE
# ============================================================

def annotate_one_replicate_shout(
    expression,
    marker_dictionary,
    replicate_name,
    minimum_cells=30,
    minimum_positive_cells=3,
    z_value=1.96,
    random_state=42,
):

    # Keep only marker genes found in the data.
    available_markers = OrderedDict()

    for cell_type, genes in marker_dictionary.items():

        genes_present = [
            gene.upper()
            for gene in genes
            if gene.upper() in expression.columns
        ]

        if genes_present:
            available_markers[cell_type] = genes_present

    if len(available_markers) == 0:
        raise ValueError(
            f"No cochlear marker genes were available "
            f"for {replicate_name}."
        )

    available_genes = list(
        expression.columns
    )

    # Literature-based binary reference:
    # 1 = known marker; 0 = not in that marker set.
    marker_reference = pd.DataFrame(
        0.0,
        index=list(available_markers.keys()),
        columns=available_genes,
    )

    for cell_type, genes in available_markers.items():
        marker_reference.loc[
            cell_type,
            genes,
        ] = 1.0

    number_cells = expression.shape[0]

    labels = np.full(
        number_cells,
        "Unknown",
        dtype=object,
    )

    selected_markers = np.full(
        number_cells,
        "",
        dtype=object,
    )

    assignment_iterations = np.full(
        number_cells,
        -1,
        dtype=int,
    )

    remaining_cells = np.arange(
        number_cells
    )

    remaining_types = list(
        available_markers.keys()
    )

    decision_records = []
    iteration = 0

    while (
        len(remaining_cells) >= minimum_cells
        and len(remaining_types) > 0
    ):

        iteration += 1

        current_expression = expression.iloc[
            remaining_cells
        ]

        # GMMs are refitted after each assignment.
        good_gene_fits = {}

        for gene in available_genes:

            fit = fit_shout_gmm(
                current_expression[
                    gene
                ].to_numpy(),
                z_value=z_value,
                minimum_cells=minimum_cells,
                minimum_positive_cells=(
                    minimum_positive_cells
                ),
                random_state=(
                    random_state + iteration
                ),
            )

            if (
                fit is not None
                and fit["good_split"]
            ):
                good_gene_fits[gene] = fit

        if len(good_gene_fits) == 0:
            print(
                f"{replicate_name}: stopped at iteration "
                f"{iteration}; no additional good-split genes."
            )
            break

        candidates = []

        for cell_type in remaining_types:

            other_types = [
                other_type
                for other_type in remaining_types
                if other_type != cell_type
            ]

            for gene in available_markers[cell_type]:

                if gene not in good_gene_fits:
                    continue

                if other_types:
                    maximum_other_expression = float(
                        marker_reference.loc[
                            other_types,
                            gene,
                        ].max()
                    )
                else:
                    maximum_other_expression = 0.0

                spread = float(
                    marker_reference.loc[
                        cell_type,
                        gene,
                    ]
                    -
                    maximum_other_expression
                )

                candidates.append(
                    {
                        "cell_type": cell_type,
                        "gene": gene,
                        "spread": spread,
                        **good_gene_fits[gene],
                    }
                )

        if len(candidates) == 0:
            print(
                f"{replicate_name}: stopped at iteration "
                f"{iteration}; no valid cell-type/gene pairs."
            )
            break

        # First rank by reference spread.
        # GMM separation resolves tied marker genes.
        candidates.sort(
            key=lambda candidate: (
                candidate["spread"],
                candidate["separation"],
                candidate["interval_gap"],
                candidate["number_positive"],
            ),
            reverse=True,
        )

        selected = candidates[0]

        selected_cell_type = selected[
            "cell_type"
        ]

        selected_gene = selected[
            "gene"
        ]

        selected_threshold = selected[
            "threshold"
        ]

        selected_expression = (
            current_expression[
                selected_gene
            ].to_numpy()
        )

        positive_cells = (
            selected_expression
            >=
            selected_threshold
        )

        assigned_cells = remaining_cells[
            positive_cells
        ]

        if (
            len(assigned_cells)
            <
            minimum_positive_cells
        ):
            break

        labels[
            assigned_cells
        ] = selected_cell_type

        selected_markers[
            assigned_cells
        ] = selected_gene

        assignment_iterations[
            assigned_cells
        ] = iteration

        decision_records.append(
            {
                "sample": str(replicate_name),
                "iteration": int(iteration),
                "cell_type": str(
                    selected_cell_type
                ),
                "gene": str(selected_gene),
                "spread": float(
                    selected["spread"]
                ),
                "threshold": float(
                    selected["threshold"]
                ),
                "mu_low": float(
                    selected["mu_low"]
                ),
                "sigma_low": float(
                    selected["sigma_low"]
                ),
                "mu_high": float(
                    selected["mu_high"]
                ),
                "sigma_high": float(
                    selected["sigma_high"]
                ),
                "interval_gap": float(
                    selected["interval_gap"]
                ),
                "separation": float(
                    selected["separation"]
                ),
                "cells_before_assignment": int(
                    len(remaining_cells)
                ),
                "cells_assigned": int(
                    len(assigned_cells)
                ),
            }
        )

        print(
            f"{replicate_name} | "
            f"iteration {iteration:02d} | "
            f"{selected_cell_type} | "
            f"{selected_gene} >= "
            f"{selected_threshold:.4f} | "
            f"{len(assigned_cells)} cells"
        )

        # Remove assigned cells.
        remaining_cells = remaining_cells[
            ~positive_cells
        ]

        # Each cell type is selected once, as in SHouT.
        remaining_types.remove(
            selected_cell_type
        )

    annotations = pd.DataFrame(
        {
            "shout_cell_type": labels,
            "shout_marker": selected_markers,
            "shout_iteration": (
                assignment_iterations
            ),
        }
    )

    decision_log = pd.DataFrame(
        decision_records
    )

    return annotations, decision_log


# ============================================================
# 9. RUN SHOUT SEPARATELY ON THE THREE REPLICATES
# ============================================================

sample_values = (
    adata.obs[SAMPLE_KEY]
    .astype(str)
    .to_numpy()
)

final_cell_types = np.full(
    adata.n_obs,
    "Unknown",
    dtype=object,
)

final_markers = np.full(
    adata.n_obs,
    "",
    dtype=object,
)

final_iterations = np.full(
    adata.n_obs,
    -1,
    dtype=int,
)

all_decision_logs = []
all_missing_markers = {}

for sample_name in pd.unique(sample_values):

    print(
        "\n"
        +
        "=" * 70
    )
    print(f"Annotating {sample_name}")
    print("=" * 70)

    sample_positions = np.flatnonzero(
        sample_values == sample_name
    )

    replicate = adata[
        sample_positions
    ]

    replicate_expression, missing_markers = (
        extract_marker_expression(
            replicate,
            EAR_CELL_TYPE_MARKERS,
        )
    )

    all_missing_markers[
        sample_name
    ] = missing_markers

    replicate_annotations, decision_log = (
        annotate_one_replicate_shout(
            expression=replicate_expression,
            marker_dictionary=(
                EAR_CELL_TYPE_MARKERS
            ),
            replicate_name=sample_name,
            minimum_cells=30,
            minimum_positive_cells=3,
            z_value=1.96,
            random_state=RANDOM_STATE,
        )
    )

    final_cell_types[
        sample_positions
    ] = replicate_annotations[
        "shout_cell_type"
    ].to_numpy()

    final_markers[
        sample_positions
    ] = replicate_annotations[
        "shout_marker"
    ].to_numpy()

    final_iterations[
        sample_positions
    ] = replicate_annotations[
        "shout_iteration"
    ].to_numpy()

    if not decision_log.empty:
        all_decision_logs.append(
            decision_log
        )


# Add results to AnnData.
adata.obs["shout_cell_type"] = pd.Categorical(
    final_cell_types
)

adata.obs["shout_marker"] = pd.Categorical(
    final_markers
)

adata.obs["shout_iteration"] = (
    final_iterations
)

if all_decision_logs:
    shout_decision_log = pd.concat(
        all_decision_logs,
        ignore_index=True,
    )
else:
    shout_decision_log = pd.DataFrame()


# ============================================================
# 10. ANNOTATE CYCLING CELLS AS A STATE
# ============================================================

cycling_dictionary = {
    "Cycling": CYCLING_MARKERS
}

cycling_expression, missing_cycling_markers = (
    extract_marker_expression(
        adata,
        cycling_dictionary,
    )
)

available_cycling_markers = [
    gene
    for gene in CYCLING_MARKERS
    if gene.upper() in cycling_expression.columns
]

if available_cycling_markers:

    available_cycling_markers = [
        gene.upper()
        for gene in available_cycling_markers
    ]

    cycling_scores = (
        cycling_expression[
            available_cycling_markers
        ]
        .mean(axis=1)
        .to_numpy()
    )

else:
    cycling_scores = np.zeros(
        adata.n_obs
    )

adata.obs["cycling_score"] = (
    cycling_scores
)

cycling_states = np.full(
    adata.n_obs,
    "Not cycling",
    dtype=object,
)

cycling_threshold_records = []

for sample_name in pd.unique(sample_values):

    sample_positions = np.flatnonzero(
        sample_values == sample_name
    )

    sample_scores = cycling_scores[
        sample_positions
    ]

    cycling_fit = fit_shout_gmm(
        sample_scores,
        z_value=1.96,
        minimum_cells=30,
        minimum_positive_cells=3,
        random_state=RANDOM_STATE,
    )

    if (
        cycling_fit is not None
        and cycling_fit["good_split"]
    ):

        cycling_positive = (
            sample_scores
            >=
            cycling_fit["threshold"]
        )

        cycling_states[
            sample_positions[
                cycling_positive
            ]
        ] = "Cycling"

        cycling_threshold_records.append(
            {
                "sample": str(sample_name),
                "threshold": float(
                    cycling_fit["threshold"]
                ),
                "cells_cycling": int(
                    cycling_positive.sum()
                ),
            }
        )

adata.obs["cycling_state"] = pd.Categorical(
    cycling_states
)

cycling_thresholds = pd.DataFrame(
    cycling_threshold_records
)


# ============================================================
# 11. OPTIONAL LEIDEN-CLUSTER CONSENSUS
# ============================================================

# Change this if your Leiden column has a different name.
CLUSTER_KEY = "leiden_res_0.50"

if CLUSTER_KEY in adata.obs.columns:

    known_cells = (
        adata.obs["shout_cell_type"]
        .astype(str)
        !=
        "Unknown"
    )

    known_annotations = adata.obs.loc[
        known_cells,
        [
            CLUSTER_KEY,
            "shout_cell_type",
        ],
    ].copy()

    if len(known_annotations) > 0:

        cluster_table = pd.crosstab(
            known_annotations[
                CLUSTER_KEY
            ],
            known_annotations[
                "shout_cell_type"
            ],
        )

        dominant_type = cluster_table.idxmax(
            axis=1
        )

        cluster_purity = (
            cluster_table.max(axis=1)
            /
            cluster_table.sum(axis=1)
        )

        final_cluster_type = (
            dominant_type.copy()
        )

        final_cluster_type.loc[
            cluster_purity < 0.60
        ] = "Mixed/uncertain"

        mapped_cluster_type = (
            adata.obs[CLUSTER_KEY]
            .map(final_cluster_type)
            .astype(object)
        )

        mapped_cluster_type = (
            mapped_cluster_type
            .fillna("Unknown")
        )

        adata.obs[
            "shout_cluster_cell_type"
        ] = pd.Categorical(
            mapped_cluster_type
        )

        cluster_summary = pd.DataFrame(
            {
                "dominant_cell_type": (
                    dominant_type
                ),
                "annotation_purity": (
                    cluster_purity
                ),
                "final_cluster_label": (
                    final_cluster_type
                ),
            }
        )

        cluster_summary.to_csv(
            OUTPUT_DIRECTORY
            /
            "cluster_consensus_annotation.csv"
        )

else:
    print(
        f"\n'{CLUSTER_KEY}' was not found. "
        "Cluster-consensus annotation was skipped."
    )


# ============================================================
# 12. SAVE TABLES
# ============================================================

cell_type_counts = pd.crosstab(
    adata.obs[SAMPLE_KEY],
    adata.obs["shout_cell_type"],
)

cell_type_fractions = pd.crosstab(
    adata.obs[SAMPLE_KEY],
    adata.obs["shout_cell_type"],
    normalize="index",
)

cell_type_counts.to_csv(
    OUTPUT_DIRECTORY
    /
    "cell_type_counts_by_replicate.csv"
)

cell_type_fractions.to_csv(
    OUTPUT_DIRECTORY
    /
    "cell_type_fractions_by_replicate.csv"
)

shout_decision_log.to_csv(
    OUTPUT_DIRECTORY
    /
    "SHOUT_decision_log.csv",
    index=False,
)

cycling_thresholds.to_csv(
    OUTPUT_DIRECTORY
    /
    "cycling_thresholds.csv",
    index=False,
)

cell_annotations = adata.obs[
    [
        SAMPLE_KEY,
        "shout_cell_type",
        "shout_marker",
        "shout_iteration",
        "cycling_score",
        "cycling_state",
    ]
].copy()

if "shout_cluster_cell_type" in adata.obs:
    cell_annotations[
        "shout_cluster_cell_type"
    ] = adata.obs[
        "shout_cluster_cell_type"
    ]

cell_annotations.to_csv(
    OUTPUT_DIRECTORY
    /
    "cell_level_SHOUT_annotations.csv"
)


# Save missing-marker report.
missing_marker_records = []

for sample_name, missing_genes in (
    all_missing_markers.items()
):
    for gene in missing_genes:
        missing_marker_records.append(
            {
                "sample": sample_name,
                "missing_gene": gene,
            }
        )

missing_marker_report = pd.DataFrame(
    missing_marker_records
)

missing_marker_report.to_csv(
    OUTPUT_DIRECTORY
    /
    "missing_marker_report.csv",
    index=False,
)


# ============================================================
# 13. SAVE ANNOTATED ANNDATA
# ============================================================

OUTPUT_H5AD = (
    OUTPUT_DIRECTORY
    /
    "week18_SHOUT_annotated.h5ad"
)

adata.write_h5ad(
    OUTPUT_H5AD
)

print(
    f"\nAnnotated AnnData saved to:\n"
    f"{OUTPUT_H5AD.resolve()}"
)


# ============================================================
# 14. PRINT RESULTS
# ============================================================

print("\nCell-type counts by replicate:")
print(cell_type_counts)

print("\nCell-type fractions by replicate:")
print(cell_type_fractions.round(3))

print("\nOverall annotation counts:")
print(
    adata.obs["shout_cell_type"]
    .value_counts()
)

print("\nSHouT decision log:")
print(shout_decision_log)


# ============================================================
# 15. UMAP VISUALIZATION
# ============================================================

FIGURE_DIRECTORY = (
    OUTPUT_DIRECTORY
    /
    "figures"
)

FIGURE_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

sc.settings.figdir = (
    FIGURE_DIRECTORY
)

if "X_umap" in adata.obsm:

    sc.pl.umap(
        adata,
        color=[
            SAMPLE_KEY,
            "shout_cell_type",
            "cycling_state",
        ],
        ncols=1,
        frameon=False,
        legend_loc="right margin",
        save="_week18_SHOUT_annotation.png",
        show=False,
    )

    if "shout_cluster_cell_type" in adata.obs:

        sc.pl.umap(
            adata,
            color=[
                "shout_cell_type",
                "shout_cluster_cell_type",
            ],
            ncols=1,
            frameon=False,
            legend_loc="right margin",
            save="_week18_SHOUT_cell_and_cluster_annotation.png",
            show=False,
        )

else:
    print(
        "\nNo UMAP coordinates were found in adata.obsm['X_umap']."
    )
    print(
        "Annotation was completed, but UMAP plotting was skipped."
    )


# ============================================================
# 16. MARKER DOT PLOT
# ============================================================

if USE_RAW:
    available_gene_names = {
        gene.upper()
        for gene in adata.raw.var_names.astype(str)
    }
else:
    available_gene_names = {
        gene.upper()
        for gene in adata.var_names.astype(str)
    }

plot_marker_dictionary = {
    cell_type: [
        gene
        for gene in marker_list
        if gene.upper() in available_gene_names
    ]
    for cell_type, marker_list
    in EAR_CELL_TYPE_MARKERS.items()
}

plot_marker_dictionary = {
    cell_type: marker_list
    for cell_type, marker_list
    in plot_marker_dictionary.items()
    if len(marker_list) > 0
}

dotplot_options = {
    "use_raw": USE_RAW,
}

if EXPRESSION_LAYER is not None:
    dotplot_options["use_raw"] = False
    dotplot_options["layer"] = (
        EXPRESSION_LAYER
    )

sc.pl.dotplot(
    adata,
    plot_marker_dictionary,
    groupby="shout_cell_type",
    standard_scale="var",
    dendrogram=False,
    save="_week18_SHOUT_marker_validation.png",
    show=False,
    **dotplot_options,
)

print("\nSHouT-style annotation completed successfully.")