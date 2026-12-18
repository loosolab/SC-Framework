"""Test gene marker functions."""

import pytest
import deprecation
import os
import re
import scanpy as sc
import numpy as np
import pandas as pd
import sctoolbox.tools.marker_genes as mg
from tests.conftest import DATA_DIR


# ---------------------------- FIXTURES -------------------------------- #

@pytest.fixture
def adata(adata_h5ad):
    """Create testing adata.

    Returns
    -------
    anndata.AnnData
        RNA-seq AnnData object with sample and condition annotations.
    """

    np.random.seed(1)  # set seed for reproducibility

    adata = adata_h5ad

    sample_names = ["C1_1", "C1_2", "C2_1", "C2_2", "C3_1", "C3_2"]
    adata.obs["samples"] = np.random.choice(sample_names, size=adata.shape[0])
    adata.obs["condition"] = adata.obs["samples"].str.split("_", expand=True)[0]
    adata.obs["condition_col"] = adata.obs["condition"]
    adata.obs["long_condition"] = ["Tooooooooo_loooooong_duplicate_1"] * (len(adata.obs) // 2) + ["Tooooooooo_loooooong_duplicate_2"] * (len(adata.obs) - len(adata.obs) // 2)

    # Raw counts for DESeq2
    adata.layers["raw"] = adata.layers["spliced"] + adata.layers["unspliced"]

    return adata


@pytest.fixture
def gene_set(adata):
    """Return subset of adata genes.

    Returns
    -------
    list
        List of 50 gene names.
    """
    return adata.var.index.to_list()[:50]


# ------------------------------ TESTS --------------------------------- #


def test_get_chromosome_genes():
    """Test if get_chromosome_genes get the right genes from the gtf."""

    gtf = os.path.join(DATA_DIR, 'genes.gtf')

    with pytest.raises(Exception):
        mg.get_chromosome_genes(gtf, "NA")

    genes_chr1 = mg.get_chromosome_genes(gtf, "chr1")
    genes_chr11 = mg.get_chromosome_genes(gtf, "chr11")

    assert genes_chr1 == ["DDX11L1", "WASH7P", "MIR6859-1"]
    assert genes_chr11 == ["DGAT2"]


@pytest.mark.parametrize("m_genes, r_genes, g_genes", [("internal", None, None),
                                                       (None, "internal", None),
                                                       (None, None, "internal")])
def test_label_genes_failure(adata, m_genes, r_genes, g_genes):
    """Test label_genes fails on incorrect parameter combination."""
    with pytest.raises(ValueError):
        mg.label_genes(adata, species=None, m_genes=m_genes, r_genes=r_genes, g_genes=g_genes)


@pytest.mark.parametrize("species, m_genes, r_genes, g_genes", [("mouse", "internal", "internal", "internal"),
                                                                (None, ["mt-Tf", "mt-Rnr1", "mt-Tv"], None, None),
                                                                (None, None, str(mg._GENELIST_LOC / "mouse_ribo_genes.txt"), None),])
def test_label_genes(adata, species, m_genes, r_genes, g_genes):
    """Test label_genes success."""
    added_columns = ["is_ribo", "is_mito", "is_gender"]
    assert not any(c in added_columns for c in adata.var.columns)

    mg.label_genes(adata, species=species, m_genes=m_genes, r_genes=r_genes, g_genes=g_genes)

    if species == "mouse":
        missing = set(added_columns) - set(adata.var.columns)  # test that columns were added
        assert len(missing) == 0
    else:
        assert "is_mito" in adata.var.columns and "is_ribo" in adata.var.columns  # is_gender is not added


@deprecation.fail_if_not_removed
def test_add_gene_expression(adata):
    """Test add_gene_expression success, overwrite and failure."""
    gene = adata.var.index[0]

    # success
    assert f"{gene}_values" not in adata.obs.columns
    mg.add_gene_expression(adata=adata, gene=gene)
    assert f"{gene}_values" in adata.obs.columns

    # repeated call silently overwrites
    mg.add_gene_expression(adata=adata, gene=gene)

    # failure
    with pytest.raises(ValueError):
        mg.add_gene_expression(adata=adata, gene="INVALID")


def test_get_rank_genes_tables(adata, tmp_path):
    """Test if rank gene tables are created and saved to excel file."""

    sc.tl.rank_genes_groups(adata, groupby="condition")

    save_path = str(tmp_path / "rank_genes.xlsx")
    tables = mg.get_rank_genes_tables(adata, out_group_fractions=True, save_excel=save_path)

    assert len(tables) == 3
    assert os.path.exists(save_path)


@pytest.mark.parametrize("alt_name", [{}, {"Tooooooooo_loooooong_duplicate_1": "Grp_1", "Tooooooooo_loooooong_duplicate_2": "Grp_2"}])
def test_get_rank_genes_tables_duplicates(adata, alt_name, tmp_path):
    """Test the handling of duplicated group names during excel write."""
    sc.tl.rank_genes_groups(adata, groupby="long_condition")

    save_path = str(tmp_path / "rank_genes.xlsx")
    if alt_name == {}:
        with pytest.raises(ValueError):
            _ = mg.get_rank_genes_tables(adata, out_group_fractions=True, save_excel=save_path, alt_name=alt_name)
    else:
        _ = mg.get_rank_genes_tables(adata, out_group_fractions=True, save_excel=save_path, alt_name=alt_name)


@pytest.mark.parametrize("kwargs", [{"var_columns": ["invalid", "columns"]}])  # save_excel must be str
def test_get_rank_genes_tables_errors(adata, kwargs):
    """Test if get_rank_gene_tables raises errors."""

    sc.tl.rank_genes_groups(adata, groupby="condition")

    with pytest.raises(ValueError):
        mg.get_rank_genes_tables(adata, out_group_fractions=True, **kwargs)


def test_mask_rank_genes(adata):
    """Test if genes are masked in adata.uns['rank_genes_groups']."""

    sc.tl.rank_genes_groups(adata, groupby="condition")

    genes = adata.var.index.tolist()[:10]
    mg.mask_rank_genes(adata, genes)
    tables = mg.get_rank_genes_tables(adata)

    for key in tables:
        table_names = tables[key]["names"].tolist()
        assert len(set(genes) - set(table_names)) == len(genes)  # all genes are masked


@pytest.mark.parametrize("condition_col, error, contrast", [
    ("not_present", "are not found in adata.obs. Available columns are:", None),
    ("condition", None, "valid"),  # with specifically selected contrasts
    ("condition_col", None, "valid"),  # contrasts with a condition column not named "condition"
    ("condition", None, None),  # with all contrasts
    ("condition", "is not valid. Valid contrasts are:", [("invalid", "invalid")])])
def test_run_deseq2(adata, condition_col, error, contrast):
    """Test if deseq2 is run and returns a dataframe."""

    # test if error is raised
    if isinstance(error, str):
        if condition_col == "not_present":
            with pytest.raises(KeyError, match=error):
                mg.run_deseq2(adata, sample_col="samples", condition_col=condition_col, layer="raw")
        elif condition_col == "condition":
            with pytest.raises(ValueError, match=error):
                mg.run_deseq2(adata, sample_col="samples", contrasts=contrast, condition_col=condition_col, layer="raw")

    else:  # should run without exceptions
        if contrast == "valid":
            conditions = list(set(adata.obs[condition_col]))
            contrast = [(conditions[0], conditions[1])]

        df = mg.run_deseq2(adata, sample_col="samples", contrasts=contrast, condition_col=condition_col, layer="raw")

        assert isinstance(df, pd.DataFrame)


def test_run_deseq2_confounders(adata):
    """Test if deseq2 runs with a confounder in the design."""

    adata.obs["batch"] = adata.obs["samples"].str[-1]
    df = mg.run_deseq2(adata, "samples", "condition", confounders="batch", layer="raw")

    assert isinstance(df, pd.DataFrame)


@pytest.fixture
def consensus_adata(adata):
    """Add two random clusters to the testing adata.

    Returns
    -------
    anndata.AnnData
        RNA-seq AnnData object with a 'cluster' column.
    """
    adata.obs["cluster"] = np.random.choice(["a", "b"], adata.n_obs)
    return adata


def _run_consensus(adata, **kwargs):
    """Run run_consensus_deg with the test defaults.

    Returns
    -------
    pd.DataFrame
        The consensus table.
    """
    params = {"cluster_col": "cluster", "sample_col": "samples", "condition_col": "condition",
              "reference": "C1", "alternative": "C2", "raw_layer": "raw", "min_cells": 5}
    params.update(kwargs)
    return mg.run_consensus_deg(adata, **params)


def test_run_consensus_deg(consensus_adata):
    """Test if run_consensus_deg returns a table per cluster and stores it in uns."""

    obs_columns = consensus_adata.obs.columns.tolist()
    df = _run_consensus(consensus_adata)

    assert isinstance(df, pd.DataFrame)
    assert set(df["cluster"]) == {"a", "b"}
    assert not df.duplicated(subset=["cluster", "gene"]).any()
    expected = ["cluster", "gene", "sc_logfoldchanges", "sc_pvals", "sc_pvals_adj", "sc_pts_C1", "sc_pts_C2",
                "pb_log2FoldChange", "pb_pvalue", "pb_padj", "C1_mean", "C2_mean",
                "sc_significant", "pb_significant", "consensus_significant"]
    assert set(expected) <= set(df.columns)
    pd.testing.assert_frame_equal(consensus_adata.uns["sctoolbox"]["consensus_deg"], df)
    assert consensus_adata.obs.columns.tolist() == obs_columns


def test_run_consensus_deg_gene_symbols(consensus_adata):
    """Test that gene_symbols adds a symbol column after 'gene' and checks adata.var."""

    consensus_adata.var["symbol"] = "sym_" + consensus_adata.var.index
    df = _run_consensus(consensus_adata, gene_symbols="symbol")

    assert df.columns[2] == "symbol"
    assert (df["symbol"] == "sym_" + df["gene"]).all()
    assert df["gene"].isin(consensus_adata.var_names).all()

    with pytest.raises(KeyError):
        _run_consensus(consensus_adata, gene_symbols="missing")


def test_run_consensus_deg_flags(consensus_adata):
    """Test that consensus_significant requires both tests and the same direction."""

    cutoff = 1.01  # every non-NaN padj passes
    df = _run_consensus(consensus_adata, pval_cutoff=cutoff)

    recomputed = ((df["sc_pvals_adj"] < cutoff) & (df["pb_padj"] < cutoff)
                  & (np.sign(df["sc_logfoldchanges"]) == np.sign(df["pb_log2FoldChange"])))
    assert (df["consensus_significant"] == recomputed).all()

    both = df["sc_pvals_adj"].notna() & df["pb_padj"].notna()
    same_sign = np.sign(df["sc_logfoldchanges"]) == np.sign(df["pb_log2FoldChange"])
    opposite = df.loc[both & ~same_sign, "consensus_significant"]
    same = df.loc[both & same_sign, "consensus_significant"]
    assert len(opposite) > 0 and not opposite.any()
    assert len(same) > 0 and same.all()

    untested = df[df["pb_padj"].isna()]
    assert not untested["pb_significant"].any()
    assert not untested["consensus_significant"].any()


def test_run_consensus_deg_skip(consensus_adata, caplog, add_logger_handler):
    """Test that a cluster without replicates is skipped with a warning."""

    adata = consensus_adata[~((consensus_adata.obs["cluster"] == "b") & (consensus_adata.obs["samples"] == "C2_2"))].copy()

    with add_logger_handler(mg.logger, caplog.handler):
        df = _run_consensus(adata)

    assert set(df["cluster"]) == {"a"}
    assert any(r.levelname == "WARNING" and "'b'" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("case", ["no_replicates", "min_cells"])
def test_run_consensus_deg_fail(consensus_adata, case):
    """Test that run_consensus_deg fails if no cluster can be tested."""

    adata = consensus_adata
    kwargs = {}
    if case == "no_replicates":
        adata = adata[adata.obs["samples"] != "C2_2"].copy()
    else:
        kwargs["min_cells"] = 10_000

    with pytest.raises(ValueError):
        _run_consensus(adata, **kwargs)


def test_run_consensus_deg_errors(consensus_adata):
    """Test the input validation of run_consensus_deg."""

    with pytest.raises(KeyError):
        _run_consensus(consensus_adata, cluster_col="invalid")

    with pytest.raises(ValueError, match="not a value of"):
        _run_consensus(consensus_adata, alternative="invalid")


def test_run_consensus_deg_technical_replicates(consensus_adata):
    """Test that technical replicates split each sample into pseudo-samples."""

    df = _run_consensus(consensus_adata, technical_replicates=3)

    expected = {f"{s}_{k}" for s in ["C1_1", "C1_2", "C2_1", "C2_2"] for k in range(1, 4)}
    sample_cols = df[df["cluster"] == "a"].dropna(axis=1, how="all").columns
    sample_cols = {c for c in sample_cols if re.fullmatch(r"C[12]_\d(_\d)?", c)}
    assert sample_cols == expected


def test_run_consensus_deg_pseudoreplication(consensus_adata, caplog, add_logger_handler):
    """Test that pseudo-samples count as replicates and trigger a pseudoreplication warning."""

    adata = consensus_adata[~((consensus_adata.obs["cluster"] == "b") & (consensus_adata.obs["samples"] == "C2_2"))].copy()

    with add_logger_handler(mg.logger, caplog.handler):
        df = _run_consensus(adata, technical_replicates=3, min_cells=1)

    assert set(df["cluster"]) == {"a", "b"}
    assert any("pseudoreplication" in r.getMessage() and "'b'" in r.getMessage() and "'C2'" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize(
    "score_name, gene_set, inplace",
    [
        ("test1", "gene_set", False),
        ("test2", os.path.join(os.path.dirname(__file__), 'data', 'test_score_genes.txt'), True)
    ],
    indirect=["gene_set"]
)
def test_score_genes(adata, score_name, gene_set, inplace):
    """Test if genes are scored and added to adata.obs."""

    assert score_name not in adata.obs.columns

    out = mg.score_genes(adata, gene_set, score_name=score_name, inplace=inplace)

    if inplace:
        assert out is None
        assert score_name in adata.obs.columns
    else:
        assert score_name not in adata.obs.columns
        assert score_name in out.obs.columns


@pytest.mark.parametrize("groupby", ["samples"])
def test_run_rank_genes(adata, groupby):
    """Test ranking genes function."""

    adata.uns["log1p"] = {"base": [1, 2, 3]}
    mg.run_rank_genes(adata, groupby=groupby, n_genes=10)
    assert adata.uns[f"rank_genes_{groupby}"]
    assert adata.uns[f"rank_genes_{groupby}_filtered"]


def test_run_rank_genes_variable(adata):
    """Test ranking on an alternative adata.var column with duplicates and the resulting tables."""

    adata.var["symbol"] = ["dup", "dup"] + adata.var.index[2:].tolist()
    mg.run_rank_genes(adata, groupby="condition", variable="symbol")
    assert adata.uns["rank_genes_condition"]["sctoolbox_params"] == {"index": "symbol"}

    tables = mg.get_rank_genes_tables(adata, key="rank_genes_condition")
    assert len(tables) == 3


def test_run_rank_genes_fail(adata):
    """Test if invalid input is caught."""

    adata = adata.copy()
    adata.obs["invalid_cat"] = "invalid"

    with pytest.raises(ValueError, match='groupby must contain at least two groups.'):
        mg.run_rank_genes(adata, groupby="invalid_cat")


def test_pairwise_rank_genes(adata):
    """Test pairwise_rank_genes success."""
    output = mg.pairwise_rank_genes(adata=adata, groupby="samples")

    assert isinstance(output, pd.DataFrame)
