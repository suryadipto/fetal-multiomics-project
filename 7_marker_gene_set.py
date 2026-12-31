
# ============================================================
# COCHLEAR MARKER-GENE SET AND MANUAL ANNOTATION
# Week-18 human cochlea — three replicates
# ============================================================

from pathlib import Path

import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt


# ============================================================
# 1. SETTINGS
# ============================================================

INPUT_FILE = Path(
    "qc/cell_type_annotation/"
    "all_replicates_manually_annotated.h5ad"
)

OUTPUT_DIR = Path("qc/marker_gene_annotation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BROAD_CLUSTER_KEY = "leiden_res_0.02"
DETAILED_CLUSTER_KEY = "leiden_res_0.50"

# Leave as None when adata.raw.var_names contains gene symbols.
#
# If var_names contains Ensembl IDs and the symbols are stored in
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
# 2. EDITABLE CLUSTER MAPPINGS
# ============================================================

# Run the script once with these dictionaries empty.
# Inspect the dotplots and marker tables, then enter mappings.
#
# Example structure only:
#
# LEVEL1_MAPPING = {
#     "0": "Mesenchymal",
#     "1": "Otic epithelial",
#     "2": "Neural/glial",
# }

LEVEL1_MAPPING = {
    # Insert broad lineage assignments here.
}

# Example structure only:
#
# LEVEL2_MAPPING = {
#     "0": "Fibroblast",
#     "1": "Supporting cell",
#     "2": "Spiral ganglion neuron",
# }

LEVEL2_MAPPING = {
    # Insert detailed cell-type assignments here.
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

if adata.raw is None:
    raise ValueError(
        "adata.raw is missing. The full log-normalized expression "
        "matrix is required for marker visualization."
    )

for cluster_key in [BROAD_CLUSTER_KEY, DETAILED_CLUSTER_KEY]:
    if cluster_key not in adata.obs:
        raise KeyError(
            f"{cluster_key!r} is missing from adata.obs. "
            "Run the multiple-resolution Leiden clustering first."
        )

    adata.obs[cluster_key] = (
        adata.obs[cluster_key].astype("category")
    )


# ============================================================
# 4. BROAD LINEAGE MARKERS
# ============================================================

# These panels are intended for broad level-1 annotation.

broad_marker_genes = {
    "Sensory hair-cell lineage": [
        "POU4F3",
        "MYO7A",
        "GFI1",
        "OTOF",
        "ESPN",
    ],

    "Prosensory/supporting lineage": [
        "SOX2",
        "JAG1",
        "LFNG",
        "HES1",
        "FGFR3",
        "PROX1",
    ],

    "Otic epithelium": [
        "EPCAM",
        "KRT8",
        "KRT18",
        "KRT19",
        "CLDN4",
    ],

    "Neuronal lineage": [
        "TUBB3",
        "SNAP25",
        "STMN2",
        "NEFL",
        "PRPH",
    ],

    "Glial/Schwann lineage": [
        "SOX10",
        "PLP1",
        "MPZ",
        "PMP22",
        "S100B",
    ],

    "Mesenchymal/stromal": [
        "COL1A1",
        "COL1A2",
        "DCN",
        "LUM",
        "COL3A1",
    ],

    "Endothelial": [
        "PECAM1",
        "VWF",
        "EMCN",
        "KDR",
        "CLDN5",
    ],

    "Pericyte/smooth muscle": [
        "RGS5",
        "PDGFRB",
        "CSPG4",
        "ACTA2",
        "TAGLN",
    ],

    "Myeloid/immune": [
        "PTPRC",
        "TYROBP",
        "LST1",
        "AIF1",
        "FCER1G",
    ],

    "Lymphoid": [
        "PTPRC",
        "CD3D",
        "CD3E",
        "NKG7",
        "GNLY",
    ],

    "Melanocytic/intermediate lineage": [
        "MITF",
        "PMEL",
        "DCT",
        "MLANA",
        "KCNJ10",
    ],

    "Strial marginal-cell lineage": [
        "KCNQ1",
        "KCNE1",
        "SLC12A2",
        "ATP1B1",
    ],

    "Strial basal-cell lineage": [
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

    "Cycling": [
        "MKI67",
        "TOP2A",
        "CENPF",
        "UBE2C",
        "TYMS",
    ],
}


# ============================================================
# 5. DETAILED COCHLEAR MARKERS
# ============================================================

# These panels support level-2 annotation.
#
# Hair-cell and strial maturation markers may not all be strongly
# expressed at week 18. Absence of a mature marker does not
# necessarily exclude an immature population.

detailed_marker_genes = {
    "General hair cells": [
        "POU4F3",
        "MYO7A",
        "GFI1",
        "OTOF",
        "ESPN",
        "CIB3",
    ],

    "Developing hair cells": [
        "ATOH1",
        "POU4F3",
        "GFI1",
        "MYO7A",
        "GPX2",
    ],

    "Inner hair-cell biased": [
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

    "Other otic epithelial": [
        "EPCAM",
        "KRT8",
        "KRT18",
        "KRT19",
        "CLDN4",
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

    "Erythroid cells": [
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
# 6. MATCH MARKERS TO THE EXPRESSION MATRIX
# ============================================================

def prepare_marker_dictionary(
    adata,
    marker_dictionary,
    gene_symbol_column=None,
):
    """
    Match marker symbols against adata.raw.var_names.

    If var_names contains Ensembl IDs, gene_symbol_column should
    identify the column in adata.raw.var containing gene symbols.
    """

    if gene_symbol_column is None:
        lookup = {
            str(var_name).upper(): str(var_name)
            for var_name in adata.raw.var_names
        }

    else:
        if gene_symbol_column not in adata.raw.var:
            raise KeyError(
                f"{gene_symbol_column!r} was not found in adata.raw.var."
            )

        lookup = {}

        for var_name, symbol in zip(
            adata.raw.var_names,
            adata.raw.var[gene_symbol_column],
        ):
            if pd.notna(symbol):
                lookup[str(symbol).upper()] = str(var_name)

    available = {}
    missing_rows = []

    for marker_group, genes in marker_dictionary.items():
        matched_genes = []

        for gene in genes:
            matched_name = lookup.get(gene.upper())

            if matched_name is not None:
                matched_genes.append(matched_name)
            else:
                missing_rows.append(
                    {
                        "marker_group": marker_group,
                        "gene": gene,
                    }
                )

        if matched_genes:
            available[marker_group] = matched_genes

    return available, pd.DataFrame(missing_rows)


broad_markers_available, broad_missing = (
    prepare_marker_dictionary(
        adata,
        broad_marker_genes,
        GENE_SYMBOL_COLUMN,
    )
)

detailed_markers_available, detailed_missing = (
    prepare_marker_dictionary(
        adata,
        detailed_marker_genes,
        GENE_SYMBOL_COLUMN,
    )
)

broad_missing.to_csv(
    OUTPUT_DIR / "missing_broad_markers.csv",
    index=False,
)

detailed_missing.to_csv(
    OUTPUT_DIR / "missing_detailed_markers.csv",
    index=False,
)

if not broad_markers_available:
    raise ValueError(
        "None of the broad marker genes were found. Check whether "
        "var_names contains Ensembl IDs and set GENE_SYMBOL_COLUMN."
    )


# ============================================================
# 7. BROAD MARKER DOTPLOT
# ============================================================

broad_dotplot = sc.pl.dotplot(
    adata,
    var_names=broad_markers_available,
    groupby=BROAD_CLUSTER_KEY,
    use_raw=True,
    gene_symbols=GENE_SYMBOL_COLUMN,
    standard_scale="var",
    figsize=(20, 9),
    dendrogram=False,
    show=False,
    return_fig=True,
)

broad_dotplot.savefig(
    OUTPUT_DIR / "01_broad_marker_dotplot.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close("all")


# ============================================================
# 8. DETAILED MARKER DOTPLOT
# ============================================================

detailed_dotplot = sc.pl.dotplot(
    adata,
    var_names=detailed_markers_available,
    groupby=DETAILED_CLUSTER_KEY,
    use_raw=True,
    gene_symbols=GENE_SYMBOL_COLUMN,
    standard_scale="var",
    figsize=(24, 12),
    dendrogram=False,
    show=False,
    return_fig=True,
)

detailed_dotplot.savefig(
    OUTPUT_DIR / "02_detailed_marker_dotplot.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close("all")


# ============================================================
# 9. CREATE EDITABLE ANNOTATION TEMPLATES
# ============================================================

def create_annotation_template(
    adata,
    cluster_key,
    mapping,
    output_file,
):
    cluster_sizes = (
        adata.obs[cluster_key]
        .value_counts()
        .sort_index()
    )

    template = pd.DataFrame(
        {
            "cluster": cluster_sizes.index.astype(str),
            "n_cells": cluster_sizes.values,
        }
    )

    template["proposed_annotation"] = (
        template["cluster"]
        .map(mapping)
        .fillna("Unassigned")
    )

    template["positive_markers"] = ""
    template["negative_markers"] = ""
    template["confidence"] = ""
    template["notes"] = ""

    template.to_csv(
        output_file,
        index=False,
    )

    return template


level1_template = create_annotation_template(
    adata=adata,
    cluster_key=BROAD_CLUSTER_KEY,
    mapping=LEVEL1_MAPPING,
    output_file=(
        OUTPUT_DIR / "level1_annotation_template.csv"
    ),
)

level2_template = create_annotation_template(
    adata=adata,
    cluster_key=DETAILED_CLUSTER_KEY,
    mapping=LEVEL2_MAPPING,
    output_file=(
        OUTPUT_DIR / "level2_annotation_template.csv"
    ),
)


# ============================================================
# 10. APPLY LEVEL-1 BROAD ANNOTATIONS
# ============================================================

adata.obs["cell_type_lvl1"] = (
    adata.obs[BROAD_CLUSTER_KEY]
    .astype(str)
    .map(LEVEL1_MAPPING)
    .fillna("Unassigned")
    .astype("category")
)


# ============================================================
# 11. APPLY LEVEL-2 DETAILED ANNOTATIONS
# ============================================================

adata.obs["cell_type_lvl2"] = (
    adata.obs[DETAILED_CLUSTER_KEY]
    .astype(str)
    .map(LEVEL2_MAPPING)
    .fillna("Unassigned")
    .astype("category")
)


# ============================================================
# 12. PLOT CLUSTERS AND ANNOTATIONS
# ============================================================

fig = sc.pl.umap(
    adata,
    color=[
        BROAD_CLUSTER_KEY,
        "cell_type_lvl1",
        DETAILED_CLUSTER_KEY,
        "cell_type_lvl2",
    ],
    ncols=2,
    wspace=0.5,
    size=3,
    legend_loc="right margin",
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "03_cluster_and_cell_type_annotations.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)

# Cluster numbers directly on UMAP.
fig = sc.pl.umap(
    adata,
    color=[
        BROAD_CLUSTER_KEY,
        DETAILED_CLUSTER_KEY,
    ],
    ncols=2,
    size=3,
    legend_loc="on data",
    legend_fontsize=8,
    show=False,
    return_fig=True,
)

fig.savefig(
    OUTPUT_DIR / "04_cluster_numbers_on_umap.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 13. OPTIONAL: DOTPLOT GROUPED BY ASSIGNED CELL TYPES
# ============================================================

# These plots become informative after filling the mappings.

if set(adata.obs["cell_type_lvl1"]) != {"Unassigned"}:
    dotplot = sc.pl.dotplot(
        adata,
        var_names=broad_markers_available,
        groupby="cell_type_lvl1",
        use_raw=True,
        gene_symbols=GENE_SYMBOL_COLUMN,
        standard_scale="var",
        figsize=(20, 9),
        show=False,
        return_fig=True,
    )

    dotplot.savefig(
        OUTPUT_DIR / "05_markers_by_level1_annotation.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")


if set(adata.obs["cell_type_lvl2"]) != {"Unassigned"}:
    dotplot = sc.pl.dotplot(
        adata,
        var_names=detailed_markers_available,
        groupby="cell_type_lvl2",
        use_raw=True,
        gene_symbols=GENE_SYMBOL_COLUMN,
        standard_scale="var",
        figsize=(24, 12),
        show=False,
        return_fig=True,
    )

    dotplot.savefig(
        OUTPUT_DIR / "06_markers_by_level2_annotation.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")


# ============================================================
# 14. EXPORT ANNOTATION SUMMARIES
# ============================================================

level1_summary = (
    adata.obs.groupby(
        [BROAD_CLUSTER_KEY, "cell_type_lvl1"],
        observed=True,
    )
    .size()
    .reset_index(name="n_cells")
)

level1_summary.to_csv(
    OUTPUT_DIR / "level1_annotation_summary.csv",
    index=False,
)

level2_summary = (
    adata.obs.groupby(
        [DETAILED_CLUSTER_KEY, "cell_type_lvl2"],
        observed=True,
    )
    .size()
    .reset_index(name="n_cells")
)

level2_summary.to_csv(
    OUTPUT_DIR / "level2_annotation_summary.csv",
    index=False,
)

adata.obs.to_csv(
    OUTPUT_DIR / "cell_metadata_with_marker_annotations.csv"
)


# ============================================================
# 15. SAVE ANNOTATED DATA
# ============================================================

FINAL_FILE = (
    OUTPUT_DIR
    / "all_replicates_marker_annotated.h5ad"
)

adata.write_h5ad(FINAL_FILE)

print("\nMarker-gene annotation workflow completed.")
print("\nLevel-1 annotations:")
print(adata.obs["cell_type_lvl1"].value_counts())

print("\nLevel-2 annotations:")
print(adata.obs["cell_type_lvl2"].value_counts())

print(f"\nSaved final dataset:\n{FINAL_FILE}")



# ====================================================================================

# References
# [1] Roccio M et al. (2018). Molecular characterization and prospective isolation of human fetal cochlear hair cell progenitors. Nature Communications.
# https://doi.org/10.1038/s41467-018-06334-7
# (Note: Human fetal cochlea; especially relevant for EPCAM, SOX2, LGR5, MYO7A, TUBB3 and PRPH.)

# [2] Burns JC et al. (2015). Single-cell RNA-Seq resolves cellular complexity in sensory organs from the neonatal inner ear. Nature Communications.
# https://doi.org/10.1038/ncomms9557
# (Note: Hair-cell and supporting-cell markers including MYO7A, POU4F3, GFI1, OTOF, JAG1, HES1, GJB2, GJB6 and SLC1A3.)

# [3] Kaiser M et al. (2022). TBX2 specifies and maintains inner hair and supporting cell fate in the Organ of Corti. Nature Communications.
# https://doi.org/10.1038/s41467-022-35214-4
# (Note: Direct support for fetal mouse IHC markers SLC17A8 and CALB2, OHC markers BCL11B, SLC26A5 and KCNQ4, and supporting-cell PROX1.)

# [4] Ranum PT et al. (2023). Cochlear transcript diversity and its role in auditory functions implied by an otoferlin short isoform. Nature Communications.
# https://doi.org/10.1038/s41467-023-38621-3
# (Note: Supports OTOF/SLC17A8 for IHCs, SLC26A5 for OHCs, SLC1A3/S100A6 for IPhC/IBC, RGS5 for pericytes and COCH/OTOS for fibroblasts.)

# [5] Maass JC et al. (2016). Transcriptomic analysis of mouse cochlear supporting-cell maturation. PLOS ONE.
# https://doi.org/10.1371/journal.pone.0167286
# (Note: Supports LFNG, FGFR3, PROX1, SOX2, LGR5 and CDKN1B as supporting-cell-associated genes.)

# [6] Petitpré C et al. (2018). Neuronal heterogeneity and stereotyped connectivity in the auditory afferent system. Nature Communications.
# https://doi.org/10.1038/s41467-018-06033-3
# (Note: Spiral ganglion neuron subtypes, including PRPH as a type-II-associated marker.)

# [7] Korrapati S et al. (2019). Single Cell and Single Nucleus RNA-Seq Reveal Cellular Heterogeneity and Homeostatic Regulatory Networks in Adult Mouse Stria Vascularis. Frontiers in Molecular Neuroscience.
# https://doi.org/10.3389/fnmol.2019.00316
# (Note: Direct source for marginal KCNQ1/KCNE1, intermediate-cell and basal CLDN11/TJP1 marker combinations.)

# [8] Wang T et al. (2024). Single-cell transcriptomic atlas of human inner-ear balance organs. Nature Communications.
# https://doi.org/10.1038/s41467-024-48491-y
# (Note: Human utricular hair, supporting, melanocytic, vascular, pericyte, macrophage and Schwann populations. This is adult vestibular—not fetal cochlear—evidence.)

# [9] Tabula Sapiens Consortium (2022). The Tabula Sapiens: a multiple-organ single-cell transcriptomic atlas of humans. Science.
# https://doi.org/10.1126/science.abl4896
# (Note: General reference for the cross-tissue epithelial, endothelial, stromal and immune marker panels.)