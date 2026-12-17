"""Test functions related to cell type annotation."""

import io
import logging
import os
import shutil
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import scanpy as sc
from sctoolbox.tools import celltype_annotation
from tests.conftest import _load_adata_scsa_h5ad


# --------------------------- FIXTURES ------------------------------ #


@pytest.fixture
def test_adata():
    """Load adata.

    Returns
    -------
    anndata.AnnData
        AnnData object for SCSA testing.
    """
    return _load_adata_scsa_h5ad()


@pytest.fixture(scope="module")
def pbmc_labelled(adata_raw, pbmc3k_processed_raw):
    """Provide 400 pbmc3k cells with raw counts and the processed louvain labels.

    Returns
    -------
    anndata.AnnData
        AnnData object with integer counts in .X and 'celltype' and 'cluster' in .obs.
    """
    adata = adata_raw.copy()  # copy, as var_names_make_unique would mutate the session object
    adata.var_names_make_unique()
    adata = adata[pbmc3k_processed_raw.obs_names, pbmc3k_processed_raw.var_names]

    cells = np.random.default_rng(0).choice(adata.n_obs, 400, replace=False)
    adata = adata[cells].copy()

    labels = pbmc3k_processed_raw.obs.loc[adata.obs_names, "louvain"].values
    adata.obs["celltype"] = labels
    adata.obs["cluster"] = labels

    return adata


@pytest.fixture(scope="module")
def celltypist_model(pbmc_labelled, tmp_path_factory):
    """Train a tiny CellTypist model on pbmc_labelled.

    Returns
    -------
    str
        Path to the model file.
    """
    import celltypist

    train = pbmc_labelled.copy()
    sc.pp.normalize_total(train, target_sum=1e4)
    sc.pp.log1p(train)

    # use_SGD, as the default solver passes multi_class, which scikit-learn >= 1.10 removed
    model = celltypist.train(train, labels="celltype", max_iter=100, n_jobs=1, use_SGD=True, random_state=0)

    path = str(tmp_path_factory.mktemp("celltypist") / "tiny.pkl")
    model.write(path)
    return path


@pytest.fixture
def scanvi_split(pbmc_labelled):
    """Split pbmc_labelled into a labelled reference and an unlabelled query.

    Returns
    -------
    tuple[anndata.AnnData, anndata.AnnData]
        The query (last 150 cells, no labels) and the reference (first 250 cells).
    """
    reference = pbmc_labelled[:250].copy()
    query = pbmc_labelled[250:].copy()
    query.obs = query.obs.drop(columns=["celltype", "cluster"])

    return query, reference


@pytest.fixture(scope="module")
def scanvi_pretrained(pbmc_labelled, tmp_path_factory):
    """Save tiny pretrained models laid out like the scvi-hub scANVI models.

    The model genes are named 'ID_<symbol>' with the symbols in var['feature_name'],
    of which the first two are the same symbol. Every third label is 'unknown'.

    Returns
    -------
    dict[str, str]
        Paths to the folders of the scANVI model with the batch key 'batch' ('scanvi'),
        a scANVI model without batch key ('scanvi_no_batch') and a scVI-only model ('scvi').
    """
    import scvi

    scvi.settings.seed = 0
    ref = pbmc_labelled[:250].copy()
    ref.var["feature_name"] = ref.var_names
    ref.var_names = [f"ID_{name}" for name in ref.var_names]
    ref.var["feature_name"] = ref.var["feature_name"].mask(np.arange(ref.n_vars) == 1, ref.var["feature_name"].iloc[0])
    ref.layers["counts"] = ref.X.copy()
    ref.obs["celltype"] = ref.obs["celltype"].cat.add_categories("unknown")
    ref.obs.loc[ref.obs_names[::3], "celltype"] = "unknown"
    ref.obs["batch"] = np.where(np.arange(ref.n_obs) % 2, "b2", "b1")

    paths = {}
    for name, batch_key in [("scanvi", "batch"), ("scanvi_no_batch", None)]:
        obj = ref.copy()
        scvi.model.SCVI.setup_anndata(obj, layer="counts", batch_key=batch_key, labels_key="celltype")
        vae = scvi.model.SCVI(obj)
        vae.train(max_epochs=2)
        lvae = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="unknown")
        lvae.train(max_epochs=2)

        paths[name] = str(tmp_path_factory.mktemp(name))
        lvae.save(paths[name], overwrite=True, save_anndata=True)

    paths["scvi"] = str(tmp_path_factory.mktemp("scvi"))
    vae.save(paths["scvi"], overwrite=True, save_anndata=True)  # the scVI model without batch key

    return paths


@pytest.fixture
def renamed_labels(pbmc_labelled):
    """Provide pbmc_labelled with 'a' and its one-to-one renamed copy 'b'.

    Returns
    -------
    anndata.AnnData
        AnnData object with the label columns 'a' and 'b' in .obs.
    """
    adata = pbmc_labelled.copy()
    adata.obs["a"] = adata.obs["celltype"].astype(str)
    adata.obs["b"] = adata.obs["a"].map(lambda c: f"type_{c}")

    return adata


SCANVI_EPOCHS = {"scvi_epochs": 2, "scanvi_epochs": 2, "query_epochs": 2}


# --------------------------- TESTS --------------------------------- #


def fetch_adata_uns(test_adata):
    """Return precalculated gene ranking dict.

    Returns
    -------
    dict
        Dictionary containing rank_genes_groups results from adata.uns.
    """
    # fetches adata.uns['rank_genes_groups] as dict from a test adata to use in
    # test_get_rank_genes
    d = test_adata.uns['rank_genes_groups']
    return d


def test_get_rank_genes(test_adata):
    """Test _get_rank_genes success."""
    d = fetch_adata_uns(test_adata)
    genes = celltype_annotation._get_rank_genes(d)
    assert len(genes) == len(set(genes))


@pytest.mark.parametrize("column", ["SCSA_pred_celltype", "test_1", "test_2"])
def test_run_scsa(test_adata, column):
    """Test run_scsa success."""
    adata = celltype_annotation.run_scsa(test_adata, species='Mouse', inplace=False, column_added=column)
    assert column in adata.obs.columns

    # derive the cluster -> celltype mapping from the returned adata; with inplace=False
    # the input object carries neither column_added nor uns['SCSA']['results']
    groupby = adata.uns['rank_genes_groups']['params']['groupby']
    annotated = adata.obs[[groupby, column]].dropna().drop_duplicates()  # clusters 5 and 6 get no SCSA row
    mapping = dict(zip(annotated[groupby].astype(str), annotated[column]))

    # Golden-output pin, captured from a run on the adata_scsa fixture with the bundled
    # cellmarker_mouse.tsv: a mismatch means the annotations changed, not that these are stale
    assert mapping == {'1': 'Fibroblast',
                       '2': 'Stage I neutrophil',
                       '3': 'Hepatocellular cell',
                       '4': 'Endothelial cell',
                       '7': 'Epithelial cell',
                       '8': 'Podocyte'}

    results = adata.uns['sctoolbox']['SCSA']['results']
    assert list(results.columns) == ['Cell Type', 'Z-score', 'Cluster']
    assert len(results) == 8604


def test_run_scsa_not_inplace(test_adata):
    """Test run_scsa with inplace=False leaves the input adata untouched."""
    column = "SCSA_pred_celltype"
    adata = celltype_annotation.run_scsa(test_adata, species='Mouse', inplace=False, column_added=column)

    # the results must only land on the returned copy, never on the caller's object;
    # test_adata.uns['sctoolbox'] always exists, as @log_anndata writes to the input
    assert 'SCSA' not in test_adata.uns.get('sctoolbox', {})
    assert 'SCSA' not in test_adata.uns
    assert column not in test_adata.obs.columns

    assert 'SCSA' in adata.uns['sctoolbox']
    assert 'SCSA' not in adata.uns
    assert column in adata.obs.columns


def test_run_scsa_no_cwd_residue(test_adata, monkeypatch, tmp_path):
    """Test run_scsa leaves no files in the working directory."""
    monkeypatch.chdir(tmp_path)

    # record the per-call temp directory to check it is removed again
    created = []
    mkdtemp = celltype_annotation.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        created.append(mkdtemp(*args, **kwargs))
        return created[-1]

    monkeypatch.setattr(celltype_annotation.tempfile, "mkdtemp", recording_mkdtemp)

    # inplace=True to also cover the storage location of the inplace branch without
    # a further SCSA run; the residue assertions below are unaffected by the mode
    celltype_annotation.run_scsa(test_adata, species='Mouse', inplace=True)

    assert list(test_adata.uns['sctoolbox']['SCSA'].keys()) == ['results', 'stderr', 'stdout', 'cmd']
    assert 'SCSA' not in test_adata.uns

    assert list(tmp_path.iterdir()) == []
    assert len(created) == 1
    assert not Path(created[0]).exists()


@pytest.mark.parametrize("key", ["invalid_key", "empty_key"])
def test_run_scsa_missing_key(test_adata, key):
    """Test run_scsa raises KeyError for a missing key and for missing params/groupby."""
    test_adata.uns["empty_key"] = {}  # key exists, but holds no 'params'/'groupby'

    with pytest.raises(KeyError):
        celltype_annotation.run_scsa(test_adata, species='Mouse', key=key)


def test_run_scsa_no_cwd_residue_on_error(test_adata, monkeypatch, tmp_path):
    """Test run_scsa leaves no files in the working directory if SCSA fails."""
    monkeypatch.chdir(tmp_path)

    created = []
    mkdtemp = celltype_annotation.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        created.append(mkdtemp(*args, **kwargs))
        return created[-1]

    monkeypatch.setattr(celltype_annotation.tempfile, "mkdtemp", recording_mkdtemp)

    # a monkeypatched subprocess.run keeps this test independent of how the command is built
    def failing_run(*args, **kwargs):
        return subprocess.CompletedProcess(args=[], returncode=1, stdout=b'', stderr=b'boom')

    monkeypatch.setattr(celltype_annotation.subprocess, "run", failing_run)

    with pytest.raises(ValueError):
        celltype_annotation.run_scsa(test_adata, species='Mouse', inplace=False)

    assert list(tmp_path.iterdir()) == []
    assert len(created) == 1
    assert not Path(created[0]).exists()


def test_get_celltype_assignment(test_adata):
    """Test that each cluster is assigned a cell type and added to adata.obs."""
    genes = test_adata.var.index.tolist()
    marker_genes_dict = {"typeA": genes[:3], "typeB": genes[3:6]}

    assignment = celltype_annotation.get_celltype_assignment(test_adata, "leiden_coarse", marker_genes_dict)

    assert set(assignment) == set(test_adata.obs["leiden_coarse"].unique())
    assert "celltype" in test_adata.obs.columns


def test_add_cellxgene_annotation(adata_fun_scope, tmp_path):
    """Test if 'cellxgene' column is added to adata.obs."""

    # Create a CSV with matching barcodes
    csv_f = tmp_path / "cellxgene_anno.csv"
    csv_f.write_text(
        "index,cellxgene_clusters\n"
        + "\n".join(f"{bc},cluster{i % 3}" for i, bc in enumerate(adata_fun_scope.obs.index))
    )

    celltype_annotation.add_cellxgene_annotation(adata_fun_scope, str(csv_f))

    assert "cellxgene_clusters" in adata_fun_scope.obs.columns


def test_celltypist_input_counts(pbmc_labelled):
    """Test _celltypist_input normalizes counts and leaves the input untouched."""
    adata = pbmc_labelled.copy()
    before = adata.X.toarray()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # e.g. expm1 overflow on counts
        result = celltype_annotation._celltypist_input(adata)

    assert np.expm1(result.X[0].toarray()).sum() == pytest.approx(1e4, rel=1e-3)
    assert np.array_equal(adata.X.toarray(), before)


def test_celltypist_input_formats(pbmc_labelled):
    """Test _celltypist_input keeps log1p 10k input and rejects other formats."""
    adata = pbmc_labelled.copy()
    lognorm = adata.copy()
    sc.pp.normalize_total(lognorm, target_sum=1e4)
    sc.pp.log1p(lognorm)
    adata.layers["lognorm"] = lognorm.X
    adata.layers["bad"] = adata.X.toarray() * 0.5 + 0.1

    result = celltype_annotation._celltypist_input(adata, layer="lognorm")
    assert np.allclose(result.X.toarray(), lognorm.X.toarray())  # float32 copy, so not exactly equal

    with pytest.raises(ValueError):
        celltype_annotation._celltypist_input(adata, layer="bad")

    with pytest.raises(KeyError):
        celltype_annotation._celltypist_input(adata, layer="invalid")


def test_run_celltypist(pbmc_labelled, celltypist_model):
    """Test run_celltypist adds labels and confidence scores without changing the data."""
    adata = pbmc_labelled.copy()
    before_X = adata.X.toarray()
    before_layers = {key: layer.copy() for key, layer in adata.layers.items()}

    assert celltype_annotation.run_celltypist(adata, model=celltypist_model, layer=None) is None

    labels = adata.obs["celltypist_predicted_labels"]
    assert labels.notna().all()
    assert len(labels) == adata.n_obs
    assert set(labels) <= set(adata.obs["celltype"])
    assert adata.obs["celltypist_conf_score"].between(0, 1).all()

    assert np.array_equal(adata.X.toarray(), before_X)
    assert adata.layers.keys() == before_layers.keys()
    for key, layer in before_layers.items():
        assert (adata.layers[key] != layer).nnz == 0


def test_run_celltypist_majority_voting(pbmc_labelled, celltypist_model):
    """Test run_celltypist assigns one majority voting label per cluster."""
    adata = pbmc_labelled.copy()

    celltype_annotation.run_celltypist(adata, model=celltypist_model, majority_voting="cluster")

    col = "celltypist_majority_voting"
    assert col in adata.obs.columns
    assert adata.obs.groupby("cluster", observed=True)[col].nunique().eq(1).all()


def test_run_celltypist_missing_column(pbmc_labelled, celltypist_model):
    """Test run_celltypist raises KeyError for a missing majority voting column."""
    with pytest.raises(KeyError):
        celltype_annotation.run_celltypist(pbmc_labelled.copy(), model=celltypist_model, majority_voting="missing")


def test_run_celltypist_model_name(pbmc_labelled, celltypist_model, tmp_path, monkeypatch):
    """Test run_celltypist downloads a named model to model_dir, without network."""
    from celltypist import models

    adata = pbmc_labelled.copy()
    default_models_path = models.models_path
    calls = []

    def fake_download(model=None, force_update=False):
        calls.append(model)
        shutil.copy(celltypist_model, os.path.join(models.models_path, model))

    monkeypatch.setattr(models, "download_models", fake_download)

    celltype_annotation.run_celltypist(adata, model="tiny_named.pkl", model_dir=str(tmp_path))

    assert (tmp_path / "tiny_named.pkl").is_file()
    assert "celltypist_predicted_labels" in adata.obs.columns
    assert models.models_path == default_models_path

    # the file exists now, so a second call does not download
    celltype_annotation.run_celltypist(adata, model="tiny_named.pkl", model_dir=str(tmp_path))
    assert calls == ["tiny_named.pkl"]

    monkeypatch.setattr(models, "download_models", lambda model=None, force_update=False: None)
    with pytest.raises(FileNotFoundError):
        celltype_annotation.run_celltypist(adata, model="other.pkl", model_dir=str(tmp_path))


def test_run_celltypist_missing_path(pbmc_labelled, tmp_path, monkeypatch):
    """Test run_celltypist raises FileNotFoundError for a missing model path without downloading."""
    from celltypist import models

    calls = []
    monkeypatch.setattr(models, "download_models", lambda model=None, force_update=False: calls.append(model))

    with pytest.raises(FileNotFoundError, match="not found"):
        celltype_annotation.run_celltypist(pbmc_labelled.copy(), model=str(tmp_path / "missing.pkl"), model_dir=str(tmp_path))
    assert calls == []


def test_lazy_imports():
    """Test sctoolbox imports without celltypist, scvi and huggingface_hub installed."""
    code = ("import sys\n"
            "sys.modules['celltypist'] = None\n"
            "sys.modules['scvi'] = None\n"
            "sys.modules['huggingface_hub'] = None\n"
            "import sctoolbox\n"
            "import sctoolbox.tools.celltype_annotation\n"
            "import sctoolbox.plotting.clustering\n")

    result = subprocess.run([sys.executable, "-c", code], check=False)

    assert result.returncode == 0


def test_run_scanvi(scanvi_split):
    """Test run_scanvi adds labels and probabilities without changing the data."""
    query, reference = scanvi_split
    query_X, query_var_names = query.X.copy(), query.var_names.copy()
    ref_X, ref_var_names, ref_obs_columns = reference.X.copy(), reference.var_names.copy(), list(reference.obs.columns)

    assert celltype_annotation.run_scanvi(query, reference, "celltype", **SCANVI_EPOCHS) is None

    labels = query.obs["scANVI_pred_celltype"]
    assert labels.notna().all()
    assert len(labels) == query.n_obs
    assert set(labels) <= set(reference.obs["celltype"])
    assert query.obs["scANVI_pred_celltype_probability"].between(0, 1).all()

    assert (query.X != query_X).nnz == 0
    assert query.var_names.equals(query_var_names)

    assert (reference.X != ref_X).nnz == 0
    assert reference.var_names.equals(ref_var_names)
    assert list(reference.obs.columns) == ref_obs_columns


@pytest.mark.parametrize("case", ["path", "extra_genes", "batch_column"])
def test_run_scanvi_inputs(scanvi_split, tmp_path, case):
    """Test run_scanvi with a reference path, extra query genes and a batch column."""
    query, reference = scanvi_split
    kwargs = {}

    if case == "path":
        path = str(tmp_path / "reference.h5ad")
        reference.write_h5ad(path)
        reference = path
    elif case == "extra_genes":
        reference = reference[:, 100:].copy()  # the query keeps genes the reference lacks
    else:
        query.obs["batch"] = np.where(np.arange(query.n_obs) % 2, "a", "b")
        reference.obs["batch"] = np.where(np.arange(reference.n_obs) % 2, "a", "b")
        kwargs["batch_column"] = "batch"

    celltype_annotation.run_scanvi(query, reference, "celltype", **kwargs, **SCANVI_EPOCHS)

    assert query.obs["scANVI_pred_celltype"].notna().all()
    assert query.obs["scANVI_pred_celltype_probability"].between(0, 1).all()


@pytest.mark.parametrize("kwargs", [{"label_column": "missing"},
                                    {"layer": "missing"},
                                    {"reference_layer": "missing"},
                                    {"batch_column": "cluster"}])  # only in the reference
def test_run_scanvi_missing_key(scanvi_split, kwargs):
    """Test run_scanvi raises KeyError for missing columns and layers."""
    query, reference = scanvi_split
    kwargs = {"label_column": "celltype"} | kwargs

    with pytest.raises(KeyError):
        celltype_annotation.run_scanvi(query, reference, **kwargs)


def test_run_scanvi_no_shared_genes(scanvi_split):
    """Test run_scanvi raises ValueError if the reference shares no genes with the query."""
    query, reference = scanvi_split
    reference.var_names = [f"renamed_{name}" for name in reference.var_names]

    with pytest.raises(ValueError):
        celltype_annotation.run_scanvi(query, reference, "celltype")


def test_run_scanvi_unknown_label(scanvi_split):
    """Test run_scanvi raises ValueError if a reference label is the reserved 'Unknown'."""
    query, reference = scanvi_split
    reference.obs["celltype"] = reference.obs["celltype"].cat.rename_categories({reference.obs["celltype"].iloc[0]: "Unknown"})

    with pytest.raises(ValueError, match="Unknown"):
        celltype_annotation.run_scanvi(query, reference, "celltype")


def test_run_scanvi_nan_labels(scanvi_split, caplog, add_logger_handler):
    """Test run_scanvi treats reference cells with NaN labels as unlabeled."""
    query, reference = scanvi_split
    reference.obs.loc[reference.obs_names[::3], "celltype"] = np.nan

    with caplog.at_level(logging.INFO), add_logger_handler(celltype_annotation.logger, caplog.handler):
        celltype_annotation.run_scanvi(query, reference, "celltype", **SCANVI_EPOCHS)

    assert f"{reference.obs['celltype'].isna().sum()} reference cells" in caplog.text
    labels = query.obs["scANVI_pred_celltype"]
    assert labels.notna().all()
    assert set(labels) <= set(reference.obs["celltype"].dropna())


def test_run_scanvi_all_nan_labels(scanvi_split):
    """Test run_scanvi raises ValueError if all reference labels are NaN."""
    query, reference = scanvi_split
    reference.obs["celltype"] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        celltype_annotation.run_scanvi(query, reference, "celltype")


@pytest.mark.parametrize("name", ["query", "reference"])
def test_run_scanvi_duplicate_var_names(scanvi_split, name):
    """Test run_scanvi raises ValueError for non-unique var_names."""
    objects = dict(zip(["query", "reference"], scanvi_split))
    obj = objects[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # anndata warns about the non-unique names
        obj.var_names = list(obj.var_names[:-1]) + [obj.var_names[0]]

    with pytest.raises(ValueError, match="var_names_make_unique"):
        celltype_annotation.run_scanvi(objects["query"], objects["reference"], "celltype")


def test_run_scanvi_random_state(scanvi_split):
    """Test run_scanvi gives the same predictions for the same random_state."""
    query, reference = scanvi_split
    query2 = query.copy()

    celltype_annotation.run_scanvi(query, reference, "celltype", random_state=1, **SCANVI_EPOCHS)
    celltype_annotation.run_scanvi(query2, reference, "celltype", random_state=1, **SCANVI_EPOCHS)

    assert query.obs["scANVI_pred_celltype"].equals(query2.obs["scANVI_pred_celltype"])
    assert np.allclose(query.obs["scANVI_pred_celltype_probability"], query2.obs["scANVI_pred_celltype_probability"])


def test_run_scanvi_no_cwd_residue(scanvi_split, monkeypatch, tmp_path):
    """Test run_scanvi leaves no files in the working directory."""
    monkeypatch.chdir(tmp_path)
    query, reference = scanvi_split

    celltype_annotation.run_scanvi(query, reference, "celltype", **SCANVI_EPOCHS)

    assert list(tmp_path.iterdir()) == []


def test_run_scanvi_reference_labels_only(scanvi_split):
    """Test run_scanvi only predicts labels present in the reference."""
    query, reference = scanvi_split
    removed = reference.obs["celltype"].value_counts().index[0]
    reference = reference[reference.obs["celltype"] != removed].copy()
    reference.obs["celltype"] = reference.obs["celltype"].cat.add_categories([removed])  # keep it as an unused category

    celltype_annotation.run_scanvi(query, reference, "celltype", **SCANVI_EPOCHS)

    assert removed not in set(query.obs["scANVI_pred_celltype"])


def assert_scanvi_predictions(adata, pbmc_labelled):
    """Assert the scANVI columns hold model labels only, never 'unknown', and probabilities."""
    labels = adata.obs["scANVI_pred_celltype"]
    assert labels.notna().all()
    assert len(labels) == adata.n_obs
    assert set(labels) <= set(pbmc_labelled[:250].obs["celltype"])  # the cells the scanvi_pretrained models know
    assert "unknown" not in set(labels)
    assert adata.obs["scANVI_pred_celltype_probability"].between(0, 1).all()


def test_run_scanvi_pretrained(scanvi_split, scanvi_pretrained, pbmc_labelled):
    """Test run_scanvi_pretrained adds model labels and probabilities without changing the data."""
    query, _ = scanvi_split
    query.layers["counts"] = query.X.copy()
    before_X, before_var_names = query.X.copy(), query.var_names.copy()
    before_layers = {key: layer.copy() for key, layer in query.layers.items()}

    assert celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"],
                                                     gene_column="feature_name", query_epochs=2) is None

    assert_scanvi_predictions(query, pbmc_labelled)
    assert (query.X != before_X).nnz == 0
    assert query.var_names.equals(before_var_names)
    assert query.layers.keys() == before_layers.keys()
    for key, layer in before_layers.items():
        assert (query.layers[key] != layer).nnz == 0


def test_run_scanvi_pretrained_model_var_names(scanvi_split, scanvi_pretrained, pbmc_labelled):
    """Test run_scanvi_pretrained matches genes by the model var_names if gene_column is None."""
    query, _ = scanvi_split
    query.var_names = [f"ID_{name}" for name in query.var_names]

    celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"], gene_column=None, query_epochs=2)

    assert_scanvi_predictions(query, pbmc_labelled)


@pytest.mark.parametrize("prefix, column", [("", "feature_name"), ("ID_", None)])
def test_run_scanvi_pretrained_gene_column_auto(scanvi_split, scanvi_pretrained, pbmc_labelled, caplog,
                                                add_logger_handler, prefix, column):
    """Test run_scanvi_pretrained finds the model gene names matching adata by default and logs the choice."""
    query, _ = scanvi_split
    query.var_names = [f"{prefix}{name}" for name in query.var_names]

    with caplog.at_level(logging.INFO), add_logger_handler(celltype_annotation.logger, caplog.handler):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"], query_epochs=1)

    assert_scanvi_predictions(query, pbmc_labelled)
    choice = f"the model .var column '{column}'" if column else "the model var_names"
    assert f"Matching genes by {choice} (gene_column='auto')" in caplog.text


def test_run_scanvi_pretrained_gene_column_auto_no_match(scanvi_split, scanvi_pretrained):
    """Test run_scanvi_pretrained raises if no model gene names match adata with gene_column='auto'."""
    query, _ = scanvi_split
    query.var_names = [f"X_{name}" for name in query.var_names]

    with pytest.raises(ValueError, match="share no genes"):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"])


@pytest.mark.parametrize("kwargs, error, match", [({"gene_column": None}, ValueError, "share no genes"),  # symbols are not the model var_names
                                                  ({"gene_column": "missing"}, KeyError, "model .var"),
                                                  ({"layer": "missing"}, KeyError, "layers"),
                                                  ({"batch_column": "missing"}, KeyError, "adata.obs")])
def test_run_scanvi_pretrained_errors(scanvi_split, scanvi_pretrained, kwargs, error, match):
    """Test run_scanvi_pretrained raises for no shared genes, missing columns and missing layers."""
    query, _ = scanvi_split

    with pytest.raises(error, match=match):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"], **kwargs)


@pytest.mark.parametrize("key, value", [("categorical_covariate_keys", ["donor"]),
                                        ("continuous_covariate_keys", ["age"]),
                                        ("size_factor_key", "size_factor")])
def test_run_scanvi_pretrained_covariates(scanvi_split, scanvi_pretrained, monkeypatch, key, value):
    """Test run_scanvi_pretrained raises a clear ValueError for a model with covariates."""
    import scvi

    query, _ = scanvi_split
    model = scvi.model.SCANVI.load(scanvi_pretrained["scanvi"])
    model.adata_manager.registry["setup_args"][key] = value
    monkeypatch.setattr(scvi.model.SCANVI, "load", lambda folder: model)

    with pytest.raises(ValueError, match=key):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"], gene_column="feature_name")


@pytest.mark.parametrize("model", ["./missing", "/missing/model", "~/missing", "a/b/c"])
def test_run_scanvi_pretrained_missing_path(scanvi_split, monkeypatch, model):
    """Test run_scanvi_pretrained raises FileNotFoundError for a missing model folder without downloading."""
    import scvi.hub

    query, _ = scanvi_split
    calls = []
    monkeypatch.setattr(scvi.hub.HubModel, "pull_from_huggingface_hub", lambda repo_name, **kwargs: calls.append(repo_name))

    with pytest.raises(FileNotFoundError, match="not found"):
        celltype_annotation.run_scanvi_pretrained(query, model=model)
    assert calls == []


def test_run_scanvi_pretrained_scvi_model(scanvi_split, scanvi_pretrained):
    """Test run_scanvi_pretrained raises a clear ValueError for a scVI-only model."""
    query, _ = scanvi_split

    with pytest.raises(ValueError, match="scANVI"):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scvi"], gene_column="feature_name")


def test_run_scanvi_pretrained_duplicate_var_names(scanvi_split, scanvi_pretrained):
    """Test run_scanvi_pretrained raises ValueError for non-unique var_names."""
    query, _ = scanvi_split
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # anndata warns about the non-unique names
        query.var_names = list(query.var_names[:-1]) + [query.var_names[0]]

    with pytest.raises(ValueError, match="var_names_make_unique"):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"], gene_column="feature_name")


@pytest.mark.parametrize("fraction", [1, 0.7])
def test_run_scanvi_pretrained_missing_genes(scanvi_split, scanvi_pretrained, caplog, add_logger_handler, fraction):
    """Test run_scanvi_pretrained logs the found model genes and warns if more than 20 % are missing."""
    query, _ = scanvi_split
    n_model = query.n_vars
    query = query[:, :int(n_model * fraction)].copy()
    n_found = query.n_vars - 2  # the first two genes share one symbol in the model and are dropped

    with caplog.at_level(logging.INFO), add_logger_handler(celltype_annotation.logger, caplog.handler):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"],
                                                  gene_column="feature_name", query_epochs=1)

    assert f"{n_found} of {n_model} model genes found in adata" in caplog.text
    warnings_logged = [record.getMessage() for record in caplog.records
                       if record.name == celltype_annotation.logger.name and record.levelno == logging.WARNING]
    if fraction == 1:
        assert warnings_logged == []
    else:
        assert len(warnings_logged) == 1
        assert f"{1 - n_found / n_model:.1%}" in warnings_logged[0]


def test_run_scanvi_pretrained_hub(scanvi_split, scanvi_pretrained, tmp_path, monkeypatch):
    """Test run_scanvi_pretrained downloads a hub id to model_dir, settings.model_dir or the default, without network."""
    import scvi.hub
    from sctoolbox import settings

    query, _ = scanvi_split
    calls = []

    def fake_pull(repo_name, cache_dir=None, **kwargs):
        calls.append((repo_name, cache_dir))
        return types.SimpleNamespace(local_dir=scanvi_pretrained["scanvi"])

    monkeypatch.setattr(scvi.hub.HubModel, "pull_from_huggingface_hub", fake_pull)
    kwargs = {"model": "org/name", "gene_column": "feature_name", "query_epochs": 1}

    celltype_annotation.run_scanvi_pretrained(query, model_dir=str(tmp_path), **kwargs)
    assert calls[-1] == ("org/name", str(tmp_path))
    assert "scANVI_pred_celltype" in query.obs.columns

    monkeypatch.setattr(settings, "model_dir", str(tmp_path / "models"))
    celltype_annotation.run_scanvi_pretrained(query, **kwargs)
    assert calls[-1] == ("org/name", settings.model_dir)  # the setter appends a slash

    monkeypatch.setattr(settings, "model_dir", "")
    celltype_annotation.run_scanvi_pretrained(query, **kwargs)
    assert calls[-1] == ("org/name", None)


def test_run_scanvi_pretrained_hub_tqdm_lock(scanvi_split, scanvi_pretrained, monkeypatch):
    """Test run_scanvi_pretrained trains after a hub pull that deletes tqdm's lock, as huggingface_hub does."""
    import scvi.hub
    from tqdm.auto import tqdm

    query, _ = scanvi_split
    bars = []

    def fake_pull(repo_name, cache_dir=None, **kwargs):
        bars.append(tqdm(total=1, file=io.StringIO()))  # a bar left in tqdm._instances, as in Jupyter
        for cls in tqdm.__mro__:
            if "_lock" in vars(cls):
                monkeypatch.delattr(cls, "_lock")
        return types.SimpleNamespace(local_dir=scanvi_pretrained["scanvi"])

    monkeypatch.setattr(scvi.hub.HubModel, "pull_from_huggingface_hub", fake_pull)

    celltype_annotation.run_scanvi_pretrained(query, model="org/name", gene_column="feature_name", query_epochs=1)

    assert "scANVI_pred_celltype" in query.obs.columns
    bars[0].close()


def test_run_scanvi_pretrained_no_cwd_residue(scanvi_split, scanvi_pretrained, monkeypatch, tmp_path):
    """Test run_scanvi_pretrained leaves no files in the working directory."""
    monkeypatch.chdir(tmp_path)
    query, _ = scanvi_split

    celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"], gene_column="feature_name",
                                              query_epochs=1)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("model, batch_column", [("scanvi", "sample"),
                                                 ("scanvi", None),
                                                 ("scanvi_no_batch", None)])
def test_run_scanvi_pretrained_batch(scanvi_split, scanvi_pretrained, pbmc_labelled, model, batch_column):
    """Test run_scanvi_pretrained with and without a batch column and a model without batch key."""
    query, _ = scanvi_split
    query.obs["sample"] = np.where(np.arange(query.n_obs) % 2, "q2", "q1")

    celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained[model], batch_column=batch_column,
                                              gene_column="feature_name", query_epochs=1)

    assert_scanvi_predictions(query, pbmc_labelled)


def test_run_scanvi_pretrained_no_batch_key(scanvi_split, scanvi_pretrained):
    """Test run_scanvi_pretrained raises ValueError for a batch column with a model without batch key."""
    query, _ = scanvi_split
    query.obs["sample"] = "q1"

    with pytest.raises(ValueError, match="batch key"):
        celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi_no_batch"],
                                                  batch_column="sample", gene_column="feature_name")


def test_run_scanvi_pretrained_no_huggingface_hub(scanvi_split, scanvi_pretrained, monkeypatch):
    """Test run_scanvi_pretrained needs huggingface_hub for hub ids only."""
    query, _ = scanvi_split
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)

    with pytest.raises(ImportError, match=r"scvi-tools\[hub\]"):
        celltype_annotation.run_scanvi_pretrained(query, model="org/name")

    celltype_annotation.run_scanvi_pretrained(query, model=scanvi_pretrained["scanvi"], gene_column="feature_name",
                                              query_epochs=1)
    assert "scANVI_pred_celltype" in query.obs.columns


def test_compare_annotations(renamed_labels):
    """Test compare_annotations gives ARI 1 for a renamed copy and a symmetric matrix."""
    adata = renamed_labels
    adata.obs["c"] = np.random.default_rng(0).permutation(adata.obs["a"].values)

    ari = celltype_annotation.compare_annotations(adata, ["a", "b", "c"])

    assert list(ari.index) == list(ari.columns) == ["a", "b", "c"]
    assert ari.loc["a", "b"] == pytest.approx(1.0)
    assert ari.loc["a", "c"] < 1
    assert np.allclose(ari.values, ari.values.T)
    assert np.allclose(np.diag(ari.values), 1.0)
    assert ((ari.values >= -1) & (ari.values <= 1)).all()


def test_compare_annotations_nan(renamed_labels):
    """Test compare_annotations ignores cells where either column is NaN."""
    adata = renamed_labels
    adata.obs.loc[adata.obs_names[::2], "b"] = np.nan

    ari = celltype_annotation.compare_annotations(adata, ["a", "b"])

    assert ari.loc["a", "b"] == pytest.approx(1.0)


def test_compare_annotations_no_shared_cells(renamed_labels, caplog, add_logger_handler):
    """Test compare_annotations gives NaN and a warning for a pair without cells labelled in both."""
    adata = renamed_labels
    adata.obs.loc[adata.obs_names[::2], "a"] = np.nan
    adata.obs.loc[adata.obs_names[1::2], "b"] = np.nan

    with caplog.at_level(logging.WARNING), add_logger_handler(celltype_annotation.logger, caplog.handler):
        ari = celltype_annotation.compare_annotations(adata, ["a", "b"])

    assert np.isnan(ari.loc["a", "b"]) and np.isnan(ari.loc["b", "a"])
    assert "'a' and 'b'" in caplog.text


def test_compare_annotations_duplicate_columns(renamed_labels):
    """Test compare_annotations raises ValueError for duplicate column names."""
    with pytest.raises(ValueError, match="duplicate"):
        celltype_annotation.compare_annotations(renamed_labels, ["a", "b", "a"])


def test_compare_annotations_missing_column(renamed_labels):
    """Test compare_annotations raises KeyError for a missing column."""
    with pytest.raises(KeyError):
        celltype_annotation.compare_annotations(renamed_labels, ["a", "missing"])
