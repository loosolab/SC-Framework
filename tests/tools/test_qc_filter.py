"""Test quality control functions."""

import pytest
import pandas as pd
import sctoolbox.tools.qc_filter as qc
import sctoolbox.utils.adata as utils
import scanpy as sc
import numpy as np
import os
import tempfile
import matplotlib.pyplot as plt
import logging
from scipy.sparse import csr_matrix

# Prevent figures from being shown, we just check that they are created
plt.switch_backend("Agg")

# --------------------------- FIXTURES ------------------------------ #


@pytest.fixture(scope="function")  # create for each test
def adata(adata_h5ad):
    """Augment the shared ``adata.h5ad`` fixture with QC variables and cell cycle genes.

    Parameters
    ----------
    adata_h5ad : anndata.AnnData
        Shared base AnnData loaded from ``DATA_DIR/adata.h5ad`` (function-scoped).

    Returns
    -------
    anndata.AnnData
        RNA-seq AnnData object with QC variables and cell cycle genes.
    """
    adata = adata_h5ad
    adata.obs['sample'] = np.random.choice(["sample1", "sample2"], size=len(adata))

    # add random groups
    adata.obs["group"] = np.random.choice(["grp1", "grp2", "grp3"], size=len(adata))
    adata.var["group"] = np.random.choice(["grp1", "grp2", "grp3"], size=len(adata.var))

    # add random boolean
    adata.obs["is_bool"] = np.random.choice([True, False], size=len(adata))
    adata.var["is_bool"] = np.random.choice([True, False], size=len(adata.var))

    # Add fake qc variables to anndata
    n1 = int(adata.shape[0] * 0.8)
    n2 = adata.shape[0] - n1

    adata.obs["qc_variable1"] = np.append(np.random.normal(size=n1), np.random.normal(size=n2, loc=1, scale=2))
    adata.obs["qc_variable2"] = np.append(np.random.normal(size=n1), np.random.normal(size=n2, loc=1, scale=3))
    adata.obs["doublet_score"] = np.append(np.random.normal(size=n1), np.random.normal(size=n2, loc=1, scale=3))
    adata.uns["scrublet"] = {}

    n1 = int(adata.shape[1] * 0.8)
    n2 = adata.shape[1] - n1

    adata.var["qc_variable1"] = np.append(np.random.normal(size=n1), np.random.normal(size=n2, loc=1, scale=2))
    adata.var["qc_variable2"] = np.append(np.random.normal(size=n1), np.random.normal(size=n2, loc=1, scale=3))

    # set gene names as index instead of ensemble ids
    adata.var = adata.var.reset_index()
    adata.var['gene'] = adata.var['gene'].astype('str')
    adata.var = adata.var.set_index('gene', drop=False)  # keep gene column
    adata.var_names_make_unique()

    # Make sure adata contains at least some cell cycle genes (mouse)
    genes = ["Gmnn", "Rad51", "Tmpo", "Cdk1"]
    adata.var.index = adata.var.index[:-len(genes)].tolist() + genes  # replace last genes with cell cycle genes

    return adata


@pytest.fixture
def threshold_dict():
    """Create dict with qc thresholds.

    Returns
    -------
    dict
        Dictionary with QC variable thresholds.
    """
    d = {"qc_variable1": {"min": 0.5, "max": 1.5},
         "qc_variable2": {"min": 0.5, "max": 1}}
    return d


@pytest.fixture
def invalid_threshold_dict():
    """Create invalid qc threshold dict.

    Returns
    -------
    dict
        Dictionary with invalid QC variable specifications.
    """
    d = {"not_present": {"notmin": 0.5, "max": 1.5},
         "qc_variable2": {"min": 0.5, "max": 1}}
    return d


@pytest.fixture
def s_list(adata):
    """Return a list of first half of adata genes.

    Returns
    -------
    list
        List of gene names for S phase.
    """
    return adata.var.index[:int(len(adata.var) / 2)].tolist()


@pytest.fixture
def g2m_list(adata):
    """Return a list of second half of adata genes.

    Returns
    -------
    list
        List of gene names for G2M phase.
    """
    return adata.var.index[int(len(adata.var) / 2):].tolist()


@pytest.fixture
def g2m_file(g2m_list):
    """
    Write a tmp file, which is deleted after usage.

    Yields
    ------
    Path to a temporary file.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = os.path.join(tmpdir, "g2m_genes.txt")

        with open(tmp, "w") as f:
            f.writelines([g + "\n" for g in g2m_list])

        yield tmp


@pytest.fixture
def s_file(s_list):
    """
    Write a tmp file, which is deleted after usage.

    Yields
    ------
    Path to a temporary file.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = os.path.join(tmpdir, "s_genes.txt")

        with open(tmp, "w") as f:
            f.writelines([g + "\n" for g in s_list])

        yield tmp


@pytest.fixture(scope="session")
def norm_dist():
    """Return a normal distribution.

    Returns
    -------
    numpy.ndarray
        Array of 1000 normally distributed values.
    """
    return np.random.normal(size=1000)


# --------------------------- TESTS --------------------------------- #


def test_calculate_qc_metrics(adata):
    """Test that QC metrics are renamed in the caller's adata.obs."""
    adata.obs["n_genes"] = 0  # outdated metric is replaced

    out = qc.calculate_qc_metrics(adata, inplace=True)

    assert out is None
    assert "n_genes" in adata.obs.columns
    assert "n_genes_by_counts" not in adata.obs.columns
    assert adata.obs["n_genes"].sum() > 0


@pytest.mark.parametrize("groupby,threads", [(None, 1), ("sample", 1), ("sample", 4)])
def test_estimate_doublets(adata, groupby, threads):
    """Test whether 'doublet_score' was added to adata.obs."""

    adata = adata.copy()  # copy adata to avoid inplace changes
    qc.estimate_doublets(adata, groupby=groupby, plot=False, threads=threads, n_prin_comps=10)  # turn plot off to avoid block during testing

    assert "doublet_score" in adata.obs.columns


def test_adjust_doublet_threshold(adata):
    """Test whether doubet_prediction is updated based on adjusted threshold."""
    threshold = 0.25
    qc.adjust_doublet_threshold(adata, threshold=threshold)

    # Column should exist
    assert "predicted_doublet" in adata.obs.columns
    assert list(adata.obs["predicted_doublet"]) == list(adata.obs["doublet_score"] > threshold)


def test_adjust_doublet_threshold_failure(adata):
    """Test whether doubet_prediction errors are caught."""
    threshold = 0.25
    with pytest.raises(KeyError, match="Column 'doublet_score' not found in adata.obs"):
        adata_copy = adata.copy()
        adata_copy.obs = adata_copy.obs.drop("doublet_score", axis=1)
        qc.adjust_doublet_threshold(adata_copy, threshold=threshold)

    with pytest.raises(KeyError, match="Key 'scrublet' not found in adata.uns. Run estimate doublet first."):
        adata_copy = adata.copy()
        adata_copy.uns.pop("scrublet")
        qc.adjust_doublet_threshold(adata_copy, threshold=threshold)


def test_gmm_threshold(norm_dist):
    """Test whether min/max threshold can be found using a gaussian mixture model."""
    threshold = qc.gmm_threshold(norm_dist, plot=True)

    assert "min" in threshold and "max" in threshold


def test_mad_threshold(norm_dist):
    """Test if thresholds can be found using the MAD score."""
    threshold = qc.mad_threshold(norm_dist, plot=True)

    assert "min" in threshold and "max" in threshold


@pytest.mark.parametrize("groupby", [None, "group"])
@pytest.mark.parametrize("columns", [None, ["qc_variable1", "qc_variable2"]])
@pytest.mark.parametrize("which", ["obs", "var"])
@pytest.mark.parametrize("fun", [qc.gmm_threshold, qc.mad_threshold, lambda arr: {"min": -1, "max": 1}])
def test_automatic_thresholds(adata, which, columns, groupby, fun):
    """Test whether automatic thresholds are successfully calculated and added to the threshold dict."""
    thresholds = qc.automatic_thresholds(adata, which=which, columns=columns, groupby=groupby, FUN=fun)

    if columns:
        # assert output only contains selected columns
        threshold_keys = sorted(thresholds.keys())
        assert threshold_keys == columns
    else:
        # assert output contains all numeric columns
        assert len(thresholds) == len(getattr(adata, which).select_dtypes("number").columns)


def test_automatic_thresholds_failure(adata):
    """Test automatic_thresholds failure."""

    with pytest.raises(ValueError):
        qc.automatic_thresholds(adata, groupby="INVALID")


def test_thresholds_as_table(threshold_dict):
    """Test whether threshold dict is successfully converted to pandas table."""

    table = qc.thresholds_as_table(threshold_dict)

    assert isinstance(table, pd.DataFrame)


def test_apply_qc_thresholds(adata):
    """Check whether adata cells were filtered by thresholds."""

    thresholds = qc.automatic_thresholds(adata, columns=["qc_variable1", "qc_variable2"])
    adata_filter = qc.apply_qc_thresholds(adata, thresholds, inplace=False)

    assert adata_filter.shape[0] < adata.shape[0]


def test_validate_threshold_dict(adata, threshold_dict):
    """Test whether threshold dict is successfully validated."""
    ret = qc.validate_threshold_dict(adata.obs, threshold_dict)
    assert ret is None


def test_validate_threshold_dict_invalid(adata, invalid_threshold_dict):
    """Test if an invalid threshold dict raises an error."""
    with pytest.raises(ValueError):
        qc.validate_threshold_dict(adata.obs, invalid_threshold_dict)


@pytest.mark.parametrize("groupby", ["group", None])
@pytest.mark.parametrize("which", ["obs", "var"])
def test_get_thresholds(adata, which, groupby):
    """Test the get_thresholds function."""
    adata = adata.copy()

    manual_thresholds = {
        "qc_variable1": None,
        "qc_variable2": {"min": None, "max": 1}
    }

    # number of expected filter metrics
    n = sum(k in getattr(adata, which).columns for k in manual_thresholds.keys())

    np.random.seed(42)
    result = qc.get_thresholds(adata=adata,
                               manual_thresholds=manual_thresholds,
                               which=which,
                               groupby=groupby)

    # assert correct number of metrics
    assert n == len(result)

    # assert all 'None' are replaced with numbers
    for v in result.values():
        assert isinstance(v, dict)

        for sup_v in v.values():  # either a dict of thresholds or for groupby a dict containing dicts
            if isinstance(sup_v, dict):
                for bot_v in sup_v.values():  # check groupby thresholds
                    assert bot_v is not None
            else:
                assert v is not None

    # test if stored thresholds are returned
    mock_thresh = {"qc_variable2": {"min": -10, "max": 10}}
    utils.add_uns_info(adata,
                       key=qc._uns_report_path[1:] + [which, "threshold"],
                       value=mock_thresh)

    stored = qc.get_thresholds(adata=adata,
                               manual_thresholds=manual_thresholds,
                               which=which,
                               groupby=groupby)
    assert stored == mock_thresh

    # test if stored are ignored
    np.random.seed(42)
    result2 = qc.get_thresholds(adata=adata,
                                manual_thresholds=manual_thresholds,
                                which=which,
                                groupby=groupby,
                                ignore_stored=True)
    assert result == result2 and stored != result2

    # test if only automatic are used
    np.random.seed(42)
    auto = qc.get_thresholds(adata=adata,
                             manual_thresholds=manual_thresholds,
                             which=which,
                             groupby=groupby,
                             only_automatic=True)
    assert auto != result and auto != stored


@pytest.mark.parametrize("which", ["obs", "var"])
def test_match_columns(adata, which, caplog, add_logger_handler):
    """Test _match_columns."""
    cols = getattr(adata, which).columns
    # collect valid column names
    test_dict = {key: None for key in cols}
    # add an invalid name
    test_dict["invalid"] = "placeholder"

    with add_logger_handler(qc.logger, caplog.handler):
        result = qc._match_columns(adata=adata, d=test_dict, which=which)

        assert len(cols) == len(result)
        assert all(c in result for c in cols)
        assert "invalid" not in result
        assert caplog.record_tuples[-1] == ('sctoolbox', logging.WARNING, f'column invalid not found in adata.{which}')


@pytest.mark.parametrize("invert", [True, False])
@pytest.mark.parametrize("which, inplace", [("obs", True), ("var", False)])
@pytest.mark.parametrize("filter_type", ["str", "list[str]", "list[bool]"])
def test_filter_object(adata, which, inplace, invert, filter_type):
    """Test whether cells/genes are filtered based on a list of cells/genes."""
    adata_copy = adata.copy()  # copy adata to avoid inplace changes
    table = getattr(adata, which)

    if filter_type == "str":
        to_filter = "is_bool"  # refers to a boolean column
        entries = table[table[to_filter]].index.tolist()
    elif filter_type == "list[str]":
        # randomly select 10% of indices to filter
        to_filter = table.sample(frac=0.1).index.tolist()
        entries = to_filter
    elif filter_type == "list[bool]":
        # create a random boolean list
        to_filter = np.random.choice([True, False], size=len(table)).tolist()
        entries = table[to_filter].index.tolist()

    out = qc._filter_object(adata_copy, to_filter, which=which, invert=invert, inplace=inplace, name="filter")

    filtered_table = getattr(adata_copy if inplace else out, which)

    # invert = True -> values should be removed
    # invert = False -> values should be kept
    assert all([(i in filtered_table.index) is not invert for i in entries])

    if inplace:
        assert adata_copy.shape != adata.shape
        assert utils.in_uns(adata_copy, ["sctoolbox", "report", "qc", which, "filter"])
    else:
        assert out.shape != adata_copy.shape
        assert utils.in_uns(out, ["sctoolbox", "report", "qc", which, "filter"])


def test_filter_object_overwrite(adata, caplog, add_logger_handler):
    """Test _filter_object overwrite."""
    adata_copy = adata.copy()

    # apply a filter to create a report
    out = qc._filter_object(adata_copy, "is_bool", name="filter", inplace=False)

    # manually add caplog handler since our logger does not propagate to root
    with add_logger_handler(qc.logger, caplog.handler):
        # try to overwrite the report created above
        qc._filter_object(out, "is_bool", name="filter", overwrite=True)
        assert "Applying filter on top of previous filter." in caplog.text


def test_filter_object_fail(adata):
    """Test whether invalid input or prefiltered data raises the correct errors."""
    adata = adata.copy()
    adata.obs["notbool"] = np.random.choice(a=[False, True, np.nan], size=adata.shape[0])

    with pytest.raises(ValueError, match="Column notbool contains values that are not of type boolean"):
        qc._filter_object(adata, "notbool", which="obs")

    with pytest.raises(ValueError, match="Column invalid not found"):
        qc._filter_object(adata, "invalid", which="obs")

    with pytest.raises(ValueError, match="Filter and AnnData dimensions differ!"):
        qc._filter_object(adata, filter=[True])

    with pytest.raises(RuntimeError, match="The anndata object appears to be filtered."):
        utils.add_uns_info(adata, key=["report", "qc", "obs", "test"], value="mock filter")
        qc._filter_object(adata, filter="is_bool", which="obs", name="test", overwrite=False)


@pytest.mark.parametrize("invert", [True, False])
def test_filter_genes(adata, invert):
    """Test filter_genes."""
    # randomly select 10% genes
    to_filter = adata.var.sample(frac=0.1).index.tolist()

    filtered = qc.filter_genes(adata=adata, genes=to_filter, invert=invert, inplace=False)

    # invert = True -> values should be kept
    # invert = False -> values should be removed
    assert all([(i in filtered.var.index) is invert for i in to_filter])


@pytest.mark.parametrize("invert", [True, False])
def test_filter_cells(adata, invert):
    """Test filter_cells."""
    # randomly select 10% cells
    to_filter = adata.obs.sample(frac=0.1).index.tolist()

    filtered = qc.filter_cells(adata=adata, cells=to_filter, invert=invert, inplace=False)

    # invert = True -> values should be kep
    # invert = False -> values should be removed
    assert all([(i in filtered.obs.index) is invert for i in to_filter])


@pytest.mark.parametrize("threshold", [0.3, 0.0])
def test_predict_sex(caplog, adata, threshold, add_logger_handler):
    """Test if predict_sex warns on invalid gene and succeeds."""
    adata = adata.copy()  # copy adata to avoid inplace changes

    # gene not in data
    with caplog.at_level(logging.INFO), add_logger_handler(qc.logger, caplog.handler):
        qc.predict_sex(adata, groupby='sample')
        assert "Selected gene is not present in the data. Prediction is skipped." in caplog.records[1].message

    # gene in data
    qc.predict_sex(adata, gene='Xkr4', gene_column='gene', groupby='sample', threshold=threshold)
    assert 'predicted_sex' in adata.obs.columns


def test_predict_sex_diff_types(caplog, adata):
    """Test predict_sex for different adata.X types."""

    adata_ndarray = adata.copy()
    adata_ndarray.X = adata_ndarray.X.toarray()
    adata_matrix = adata_ndarray.copy()
    adata_matrix.X = np.asmatrix(adata_matrix.X)

    # ndarray
    qc.predict_sex(adata_ndarray, gene='Xkr4', gene_column='gene', groupby='sample')
    assert 'predicted_sex' in adata_ndarray.obs.columns

    # matrix
    qc.predict_sex(adata_matrix, gene='Xkr4', gene_column='gene', groupby='sample')
    assert 'predicted_sex' in adata_matrix.obs.columns


def test_predict_cell_cycle_species(adata):
    """Test cell cycle prediction with species parameter."""
    expected_columns = ["S_score", "G2M_score", "phase"]
    adata.obs = adata.obs.drop(columns=[c for c in expected_columns if c in adata.obs.columns])
    assert not any(c in adata.obs.columns for c in expected_columns)

    out = qc.predict_cell_cycle(adata, species="mouse", inplace=False)

    assert not any(c in adata.obs.columns for c in expected_columns)
    assert all(c in out.obs.columns for c in expected_columns)


def test_predict_cell_cycle_from_file(adata, s_file, g2m_file):
    """Test cell cycle prediction with gene list files."""
    expected_columns = ["S_score", "G2M_score", "phase"]
    adata.obs = adata.obs.drop(columns=[c for c in expected_columns if c in adata.obs.columns])
    assert not any(c in adata.obs.columns for c in expected_columns)

    out = qc.predict_cell_cycle(adata, species=None, s_genes=s_file, g2m_genes=g2m_file, inplace=True)

    assert out is None
    assert all(c in adata.obs.columns for c in expected_columns)


def test_predict_cell_cycle_from_list(adata, s_list, g2m_list):
    """Test cell cycle prediction with gene lists."""
    expected_columns = ["S_score", "G2M_score", "phase"]
    adata.obs = adata.obs.drop(columns=[c for c in expected_columns if c in adata.obs.columns])
    assert not any(c in adata.obs.columns for c in expected_columns)

    out = qc.predict_cell_cycle(adata, species=None, s_genes=s_list, g2m_genes=g2m_list, inplace=True)

    assert out is None
    assert all(c in adata.obs.columns for c in expected_columns)


def test_predict_cell_cycle_gene_column(adata):
    """Test cell cycle prediction with gene symbols from a .var column."""
    genes = adata.var["gene"].tolist()

    out = qc.predict_cell_cycle(adata, species=None, s_genes=genes[:3], g2m_genes=genes[3:6], gene_column="gene", plot=False, inplace=False)

    assert all(c in out.obs.columns for c in ["S_score", "G2M_score", "phase"])


def test_predict_cell_cycle_invalid_species(adata):
    """Test cell cycle prediction with invalid species."""
    with pytest.raises(ValueError):
        qc.predict_cell_cycle(adata, species="unicorn")


# Define the test function
def test_denoise_data(mocker):
    """Test denoise_data."""

    # Mock the AnnData objects
    adata = sc.AnnData(np.random.rand(100, 10))
    adata_raw = sc.AnnData(np.random.rand(100, 10))

    # Set the X attribute to simulate real data
    adata.X = csr_matrix(np.random.rand(100, 10))
    adata_raw.X = csr_matrix(np.random.rand(100, 10))

    # Mock the model class and its methods
    mock_model = mocker.patch('scar.model')
    mock_scar_instance = mock_model.return_value
    mock_scar_instance.train.return_value = None
    mock_scar_instance.inference.return_value = None
    mock_scar_instance.native_counts = np.random.rand(100, 10)

    # Mock the logger
    mock_logger = mocker.patch('sctoolbox.tools.qc_filter.logger')

    # Call the function
    result = qc.denoise_data(adata, adata_raw, feature_type='Gene Expression', epochs=10, prob=0.99, save=None, verbose=False)

    # Assertions
    assert isinstance(result, sc.AnnData)
    assert result.X.shape == adata.X.shape
    assert utils.in_uns(result, ["sctoolbox", "report", "qc", "denoise"])

    # Ensure the logger methods were called
    assert mock_logger.info.call_count == 3

    with pytest.raises(RuntimeError, match="The anndata object appears to be denoised."):
        qc.denoise_data(result, adata_raw, feature_type='Gene Expression', epochs=10, prob=0.99, save=None, verbose=False, overwrite=False)

    # overwrite denoising
    qc.denoise_data(result, adata_raw, feature_type='Gene Expression', epochs=10, prob=0.99, save=None, verbose=False, overwrite=True)
    assert "Applying denoising on top of previous denoising." in mock_logger.warning.call_args[0][0]
