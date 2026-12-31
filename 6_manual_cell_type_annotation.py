
# ============================================================
# MANUAL CELL-TYPE ANNOTATION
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
    "qc/post_clustering_qc/"
    "all_replicates_postQC_reclustered.h5ad"
)

OUTPUT_DIR = Path("qc/cell_type_annotation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Resolutions to compare
LEIDEN_RESOLUTIONS = [0.02, 0.50, 2.00]

# Use the intermediate resolution for initial annotation.
ANNOTATION_CLUSTER_KEY = "leiden_res_0.50"

RANDOM_STATE = 42

# If var_names are gene symbols, leave this as None.
#
# If var_names are Ensembl IDs and symbols are stored in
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
# 2. MANUAL CLUSTER-TO-CELL-TYPE MAPPING
# ============================================================

# Run the script once with this dictionary empty.
#
# Then inspect:
#   01_leiden_resolution_comparison.png
#   02_cochlear_marker_dotplot.png
#   05_top_cluster_markers_dotplot.png
#   cluster_marker_genes.csv
#   cluster_annotation_template.csv
#
# After inspection, enter the cluster labels below and rerun.
#
# Example only:
#
# CLUSTER_TO_CELL_TYPE = {
#     "0": "Mesenchymal / fibroblast",
#     "1": "Otic epithelium",
#     "2": "Endothelial",
# }

CLUSTER_TO_CELL_TYPE = {
    # Insert your reviewed cluster assignments here.
}

# Optional annotation-confidence labels.
#
# Recommended values:
#   "High"
#   "Moderate"
#   "Low"
#   "Unresolved"

CLUSTER_TO_CONFIDENCE = {
    # "0": "High",
    # "1": "Moderate",
}


# ============================================================
# 3. LOAD DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE.resolve()}"
    )

adata = sc.read_h5ad(INPUT_FILE)

print(adata)
print(f"Cells: {adata.n_obs:,}")
print(f"Genes in current matrix: {adata.n_vars:,}")

if "X_umap" not in adata.obsm:
    raise KeyError(
        "X_umap is missing. Run PCA, neighbors and UMAP first."
    )

if "neighbors" not in adata.uns:
    raise KeyError(
        "The neighbor graph is missing. Run sc.pp.neighbors() first."
    )

if adata.raw is None:
    raise ValueError(
        "adata.raw is missing. Marker-gene analysis requires the "
        "full log-normalized expression matrix stored in adata.raw."
    )

if "replicate" in adata.obs:
    BATCH_KEY = "replicate"
elif "sample" in adata.obs:
    BATCH_KEY = "sample"
else:
    BATCH_KEY = None


# ============================================================
# 4. GENERATE MULTIPLE LEIDEN RESOLUTIONS
# ============================================================

for resolution in LEIDEN_RESOLUTIONS:
    cluster_key = f"leiden_res_{resolution:.2f}"

    sc.tl.leiden(
        adata,
        key_added=cluster_key,
        resolution=resolution,
        flavor="igraph",
        directed=False,
        use_weights=True,
        n_iterations=2,
        random_state=RANDOM_STATE,
    )

    adata.obs[cluster_key] = (
        adata.obs[cluster_key].astype("category")
    )

    print(
        f"{cluster_key}: "
        f"{adata.obs[cluster_key].nunique()} clusters"
    )


# ============================================================
# 5. COMPARE CLUSTERING RESOLUTIONS
# ============================================================

resolution_keys = [
    f"leiden_res_{resolution:.2f}"
    for resolution in LEIDEN_RESOLUTIONS
]

fig = sc.pl.umap(
    adata,
    color=resolution_keys,
    legend_loc="on data",
    legend_fontsize=8,
    ncols=3,
    size=3,
    wspace=0.35,
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "01_leiden_resolution_comparison.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 6. CANDIDATE COCHLEAR MARKER PANELS
# ============================================================

# These are candidate panels, not automatic ground-truth labels.
# Final annotation should use combinations of positive and
# negative markers, cluster DE genes and biological context.

marker_genes = {
    "Hair-cell program": [
        "POU4F3",
        "MYO7A",
        "GFI1",
        "ATOH1",
        "OTOF",
        "PCDH15",
        "USH1C",
    ],

    "Otic/supporting epithelium": [
        "SOX2",
        "JAG1",
        "LFNG",
        "HES1",
        "FGFR3",
        "PROX1",
        "LGR5",
        "S100A1",
    ],

    "General epithelium": [
        "EPCAM",
        "KRT8",
        "KRT18",
        "KRT19",
        "CLDN4",
        "CLDN10",
    ],

    "Spiral ganglion neurons": [
        "SNAP25",
        "TUBB3",
        "STMN2",
        "NEFL",
        "NEFM",
        "PRPH",
        "ISL1",
    ],

    "Schwann/glial cells": [
        "SOX10",
        "S100B",
        "PLP1",
        "MPZ",
        "SLC1A3",
        "FABP7",
    ],

    "Mesenchymal/fibroblast": [
        "COL1A1",
        "COL1A2",
        "COL3A1",
        "DCN",
        "LUM",
        "COL6A1",
        "PDGFRA",
    ],

    "Endothelial": [
        "PECAM1",
        "VWF",
        "EMCN",
        "KDR",
        "ESAM",
        "CLDN5",
        "RAMP2",
    ],

    "Pericyte/vascular smooth muscle": [
        "RGS5",
        "PDGFRB",
        "CSPG4",
        "MCAM",
        "ACTA2",
        "TAGLN",
        "MYL9",
    ],

    "Macrophage/myeloid": [
        "PTPRC",
        "TYROBP",
        "LST1",
        "AIF1",
        "FCER1G",
        "C1QA",
        "C1QB",
        "C1QC",
    ],

    "Lymphoid": [
        "PTPRC",
        "CD3D",
        "CD3E",
        "TRBC1",
        "NKG7",
        "GNLY",
    ],

    "Melanocyte/intermediate-cell program": [
        "MITF",
        "MLANA",
        "PMEL",
        "DCT",
        "TYR",
        "KCNJ10",
    ],

    "Strial marginal-cell program": [
        "KCNQ1",
        "KCNE1",
        "SLC12A2",
        "ATP1B1",
        "CLDN10",
    ],

    "Strial basal-cell program": [
        "CLDN11",
        "KRT5",
        "KRT14",
        "TP63",
    ],

    "Erythroid": [
        "HBA1",
        "HBA2",
        "HBB",
        "ALAS2",
        "GYPA",
    ],

    "Cycling cells": [
        "MKI67",
        "TOP2A",
        "CENPF",
        "UBE2C",
        "TYMS",
        "PCNA",
    ],
}


# ============================================================
# 7. MATCH MARKERS TO THE DATASET
# ============================================================

if GENE_SYMBOL_COLUMN is None:
    raw_gene_lookup = {
        str(gene).upper(): str(gene)
        for gene in adata.raw.var_names
    }

else:
    if GENE_SYMBOL_COLUMN not in adata.raw.var:
        raise KeyError(
            f"{GENE_SYMBOL_COLUMN!r} is not present in adata.raw.var."
        )

    raw_gene_lookup = {}

    for var_name, gene_symbol in zip(
        adata.raw.var_names,
        adata.raw.var[GENE_SYMBOL_COLUMN],
    ):
        if pd.notna(gene_symbol):
            raw_gene_lookup[str(gene_symbol).upper()] = str(var_name)


available_markers = {}
missing_marker_rows = []

for cell_type, genes in marker_genes.items():
    genes_found = []
    genes_missing = []

    for gene in genes:
        matched_gene = raw_gene_lookup.get(gene.upper())

        if matched_gene is not None:
            genes_found.append(matched_gene)
        else:
            genes_missing.append(gene)

    if genes_found:
        available_markers[cell_type] = genes_found

    for gene in genes_missing:
        missing_marker_rows.append(
            {
                "marker_panel": cell_type,
                "missing_gene": gene,
            }
        )

if not available_markers:
    raise ValueError(
        "None of the marker genes were found. Your var_names may "
        "contain Ensembl IDs. Set GENE_SYMBOL_COLUMN to the column "
        "in adata.raw.var containing gene symbols."
    )

pd.DataFrame(missing_marker_rows).to_csv(
    OUTPUT_DIR / "missing_candidate_marker_genes.csv",
    index=False,
)

print("\nAvailable marker genes:")

for cell_type, genes in available_markers.items():
    print(f"{cell_type}: {len(genes)} genes")


# ============================================================
# 8. COCHLEAR MARKER DOTPLOT
# ============================================================

sc.tl.dendrogram(
    adata,
    groupby=ANNOTATION_CLUSTER_KEY,
    use_rep="X_pca",
)

dotplot = sc.pl.dotplot(
    adata,
    var_names=available_markers,
    groupby=ANNOTATION_CLUSTER_KEY,
    use_raw=True,
    gene_symbols=GENE_SYMBOL_COLUMN,
    standard_scale="var",
    dendrogram=True,
    swap_axes=False,
    show=False,
    return_fig=True,
)

dotplot.savefig(
    OUTPUT_DIR / "02_cochlear_marker_dotplot.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close("all")


# ============================================================
# 9. SCORE CANDIDATE MARKER PROGRAMS
# ============================================================

marker_score_columns = []
marker_score_key_to_label = {}

for marker_label, genes in available_markers.items():
    safe_label = re.sub(
        r"[^A-Za-z0-9]+",
        "_",
        marker_label,
    ).strip("_").lower()

    score_key = f"score_{safe_label}"

    sc.tl.score_genes(
        adata,
        gene_list=genes,
        score_name=score_key,
        use_raw=True,
        random_state=RANDOM_STATE,
    )

    marker_score_columns.append(score_key)
    marker_score_key_to_label[score_key] = marker_label


# Plot marker-program scores in groups to keep figures readable.
panels_per_figure = 6

for start in range(
    0,
    len(marker_score_columns),
    panels_per_figure,
):
    selected_scores = marker_score_columns[
        start:start + panels_per_figure
    ]

    fig = sc.pl.umap(
        adata,
        color=selected_scores,
        ncols=3,
        size=3,
        wspace=0.4,
        color_map="viridis",
        show=False,
        return_fig=True,
    )

    figure_number = start // panels_per_figure + 1

    fig.savefig(
        OUTPUT_DIR
        / f"03_marker_program_scores_part_{figure_number}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


# Export average marker-program scores per cluster.
marker_score_summary = (
    adata.obs.groupby(
        ANNOTATION_CLUSTER_KEY,
        observed=True,
    )[marker_score_columns]
    .mean()
    .rename(columns=marker_score_key_to_label)
)

marker_score_summary.to_csv(
    OUTPUT_DIR / "cluster_marker_program_scores.csv"
)


# ============================================================
# 10. IDENTIFY CLUSTER-ENRICHED GENES
# ============================================================

RANK_KEY = "rank_genes_manual_annotation"

sc.tl.rank_genes_groups(
    adata,
    groupby=ANNOTATION_CLUSTER_KEY,
    method="wilcoxon",
    reference="rest",
    use_raw=True,
    pts=True,
    tie_correct=True,
    key_added=RANK_KEY,
)

# Plot the top genes as ranked lists.
sc.pl.rank_genes_groups(
    adata,
    key=RANK_KEY,
    n_genes=15,
    gene_symbols=GENE_SYMBOL_COLUMN,
    sharey=False,
    show=False,
)

plt.gcf().savefig(
    OUTPUT_DIR / "04_top_cluster_marker_rankings.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close("all")


# ============================================================
# 11. EXPORT COMPLETE MARKER TABLE
# ============================================================

cluster_marker_tables = []

cluster_categories = (
    adata.obs[ANNOTATION_CLUSTER_KEY]
    .cat.categories
    .astype(str)
)

for cluster in cluster_categories:
    cluster_markers = sc.get.rank_genes_groups_df(
        adata,
        group=cluster,
        key=RANK_KEY,
    )

    cluster_markers.insert(
        0,
        "cluster",
        cluster,
    )

    if (
        GENE_SYMBOL_COLUMN is not None
        and GENE_SYMBOL_COLUMN in adata.raw.var
    ):
        gene_symbol_map = pd.Series(
            adata.raw.var[GENE_SYMBOL_COLUMN].values,
            index=adata.raw.var_names,
        )

        cluster_markers["gene_symbol"] = (
            cluster_markers["names"].map(gene_symbol_map)
        )

    cluster_marker_tables.append(cluster_markers)

all_cluster_markers = pd.concat(
    cluster_marker_tables,
    ignore_index=True,
)

all_cluster_markers.to_csv(
    OUTPUT_DIR / "cluster_marker_genes.csv",
    index=False,
)

# A filtered table for easier inspection.
filtered_cluster_markers = all_cluster_markers.loc[
    (all_cluster_markers["pvals_adj"] < 0.05)
    & (all_cluster_markers["logfoldchanges"] > 0.25)
].copy()

filtered_cluster_markers.to_csv(
    OUTPUT_DIR / "cluster_marker_genes_filtered.csv",
    index=False,
)

# Top 20 significant markers from each cluster.
top_markers = (
    filtered_cluster_markers
    .sort_values(
        ["cluster", "scores"],
        ascending=[True, False],
    )
    .groupby("cluster", observed=True)
    .head(20)
)

top_markers.to_csv(
    OUTPUT_DIR / "top20_markers_per_cluster.csv",
    index=False,
)


# ============================================================
# 12. TOP CLUSTER-MARKER DOTPLOT
# ============================================================

sc.pl.rank_genes_groups_dotplot(
    adata,
    key=RANK_KEY,
    groupby=ANNOTATION_CLUSTER_KEY,
    n_genes=5,
    use_raw=True,
    gene_symbols=GENE_SYMBOL_COLUMN,
    standard_scale="var",
    dendrogram=True,
    show=False,
)

plt.gcf().savefig(
    OUTPUT_DIR / "05_top_cluster_markers_dotplot.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close("all")


# ============================================================
# 13. CHECK REPLICATE REPRESENTATION
# ============================================================

if BATCH_KEY is not None:
    cluster_replicate_counts = pd.crosstab(
        adata.obs[ANNOTATION_CLUSTER_KEY],
        adata.obs[BATCH_KEY],
    )

    cluster_replicate_proportions = pd.crosstab(
        adata.obs[ANNOTATION_CLUSTER_KEY],
        adata.obs[BATCH_KEY],
        normalize="index",
    )

    cluster_replicate_counts.to_csv(
        OUTPUT_DIR
        / "annotation_cluster_by_replicate_counts.csv"
    )

    cluster_replicate_proportions.to_csv(
        OUTPUT_DIR
        / "annotation_cluster_by_replicate_proportions.csv"
    )

    ax = cluster_replicate_proportions.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 5),
        width=0.85,
    )

    ax.set_xlabel(ANNOTATION_CLUSTER_KEY)
    ax.set_ylabel("Proportion of cluster")
    ax.set_title("Replicate composition of annotation clusters")

    ax.legend(
        title=BATCH_KEY,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR
        / "06_annotation_cluster_replicate_composition.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close()


# ============================================================
# 14. CREATE ANNOTATION TEMPLATE
# ============================================================

cluster_sizes = (
    adata.obs[ANNOTATION_CLUSTER_KEY]
    .value_counts()
    .sort_index()
)

annotation_template = pd.DataFrame(
    {
        "cluster": cluster_sizes.index.astype(str),
        "n_cells": cluster_sizes.values,
    }
)

annotation_template["cell_type_manual"] = (
    annotation_template["cluster"]
    .map(CLUSTER_TO_CELL_TYPE)
    .fillna("Unassigned")
)

annotation_template["annotation_confidence"] = (
    annotation_template["cluster"]
    .map(CLUSTER_TO_CONFIDENCE)
    .fillna("Unresolved")
)

annotation_template["supporting_markers"] = ""
annotation_template["contradictory_markers"] = ""
annotation_template["notes"] = ""

annotation_template.to_csv(
    OUTPUT_DIR / "cluster_annotation_template.csv",
    index=False,
)


# ============================================================
# 15. APPLY MANUAL ANNOTATIONS
# ============================================================

cluster_as_string = (
    adata.obs[ANNOTATION_CLUSTER_KEY].astype(str)
)

adata.obs["cell_type_manual"] = (
    cluster_as_string
    .map(CLUSTER_TO_CELL_TYPE)
    .fillna("Unassigned")
    .astype("category")
)

adata.obs["annotation_confidence"] = (
    cluster_as_string
    .map(CLUSTER_TO_CONFIDENCE)
    .fillna("Unresolved")
    .astype("category")
)


# ============================================================
# 16. PLOT MANUAL ANNOTATIONS
# ============================================================

fig = sc.pl.umap(
    adata,
    color=[
        ANNOTATION_CLUSTER_KEY,
        "cell_type_manual",
        "annotation_confidence",
    ],
    legend_loc="right margin",
    ncols=2,
    size=3,
    wspace=0.45,
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "07_manual_cell_type_annotations.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)

# Cluster labels displayed directly on the UMAP.
fig = sc.pl.umap(
    adata,
    color=ANNOTATION_CLUSTER_KEY,
    legend_loc="on data",
    legend_fontsize=9,
    size=3,
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "08_annotation_cluster_labels_on_umap.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 17. EXPORT FINAL ANNOTATION SUMMARY
# ============================================================

annotation_summary = (
    adata.obs.groupby(
        [
            ANNOTATION_CLUSTER_KEY,
            "cell_type_manual",
            "annotation_confidence",
        ],
        observed=True,
    )
    .size()
    .reset_index(name="n_cells")
)

annotation_summary.to_csv(
    OUTPUT_DIR / "manual_annotation_summary.csv",
    index=False,
)

adata.obs.to_csv(
    OUTPUT_DIR / "cell_metadata_with_manual_annotations.csv"
)


# ============================================================
# 18. SAVE ANNOTATED DATASET
# ============================================================

FINAL_FILE = (
    OUTPUT_DIR
    / "all_replicates_manually_annotated.h5ad"
)

adata.write_h5ad(FINAL_FILE)

print("\nManual annotation workflow completed.")
print(f"Annotation cluster key: {ANNOTATION_CLUSTER_KEY}")
print(f"Number of clusters: {adata.obs[ANNOTATION_CLUSTER_KEY].nunique()}")
print("\nCurrent cell-type counts:")
print(adata.obs["cell_type_manual"].value_counts())
print(f"\nSaved annotated dataset:\n{FINAL_FILE}")


# =================================================================================

# References

# [1] Roccio M et al. (2018). Molecular characterization and prospective isolation of human fetal cochlear hair cell progenitors. Nature Communications.
# https://doi.org/10.1038/s41467-018-06334-7
# (Note: Most relevant for human fetal cochlear EPCAM, SOX2, LGR5, MYO7A, TUBB3 and PRPH.)

# [2] Burns JC et al. (2015). Single-cell RNA-Seq resolves cellular complexity in sensory organs from the neonatal inner ear. Nature Communications.
# https://doi.org/10.1038/ncomms9557
# (Note: Supports the core hair-cell and supporting-cell panels, including MYO7A, POU4F3, GFI1, OTOF, JAG1, HES1, LFNG, FGFR3 and PROX1.)

# [3] Kolla L et al. (2020). Characterization of the development of the mouse cochlear epithelium at the single-cell level. Nature Communications.
# https://doi.org/10.1038/s41467-020-16113-y
# (Note: Particularly useful for distinguishing developmental prosensory and supporting-cell populations.)

# [4] Wang T et al. (2024). Single-cell transcriptomic atlas reveals increased regeneration in diseased human inner ear balance organs. Nature Communications.
# https://doi.org/10.1038/s41467-024-48491-y
# (Note: Provides human inner-ear evidence for hair cells, supporting cells, melanocytes, vascular cells, pericytes, macrophages and Schwann cells. However, this is an adult utricle study, not fetal cochlea, so it supports broad human inner-ear identity only. It should not be used to imply regeneration in the cochlea.)

# [5] Gu S et al. (2020). Characterization of rare spindle and root cell transcriptional profiles in the stria vascularis of the adult mouse cochlea. Scientific Reports.
# https://doi.org/10.1038/s41598-020-75238-8
# (Note: Supports interpretation of strial cell types and the KCNQ1/KCNE1, KCNJ10 and CLDN11 framework.)

# [6] Sun G et al. (2023). Single-cell transcriptomic atlas of mouse cochlear aging. Protein & Cell.
# https://doi.org/10.1093/procel/pwac058
# (Note: A whole-cochlea reference containing sensory, neuronal, glial, strial, fibrocyte, vascular and immune populations.)

# [7] Jean P et al. (2023). Single-cell transcriptomic profiling of the mouse cochlea: an atlas for targeted therapies. PNAS.
# https://doi.org/10.1073/pnas.2221744120
# (Note: A broad postnatal mouse cochlear atlas useful for verifying whole-cochlea populations and subtype-specific marker combinations.)