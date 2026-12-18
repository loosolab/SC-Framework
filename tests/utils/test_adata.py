"""Test adata.py functions."""

import pytest
import scanpy as sc
import scipy
import os
import numpy as np
import pandas as pd

import sctoolbox.utils.adata as utils

# ---------------------------- HELPER ------------------------------- #


def color_values(colors):
    """Return the color values of a dict- or list-shaped '*_colors' uns entry.

    Parameters
    ----------
    colors : dict | list | np.ndarray
        Value of an adata.uns['*_colors'] entry.

    Returns
    -------
    list
        The color values.
    """
    return list(colors.values()) if isinstance(colors, dict) else list(colors)


# --------------------------- FIXTURES ------------------------------ #


@pytest.fixture
def adata1():
    """Load scanpy moignard15 adata.

    Returns
    -------
    sc.AnnData
        Moignard15 dataset from scanpy.
    """
    return sc.datasets.moignard15()


@pytest.fixture
def adata(random_adata):
    """Return adata object with 3 groups.

    Parameters
    ----------
    random_adata : sc.AnnData
        Shared synthetic-AnnData object from ``tests/conftest.py``.

    Returns
    -------
    sc.AnnData
        Random AnnData object with 3 groups (C1, C2, C3) and test layers.
    """

    adata = random_adata
    adata.obs["group"] = np.random.choice(["C1", "C2", "C3"], size=adata.shape[0])

    # add some layers for testing
    adata.raw = adata.copy()
    adata.layers["layer"] = adata.X.copy() * 2

    return adata


# --------------------------- TESTS ------------------------------ #


def test_get_adata_subsets(adata):
    """Test if adata subsets are returned correctly."""

    subsets = utils.get_adata_subsets(adata, "group")

    for group, sub_adata in subsets.items():
        assert sub_adata.obs["group"].iloc[0] == group
        assert sub_adata.obs["group"].nunique() == 1


@pytest.mark.parametrize("sparse", [True, False])
def test_add_expr_to_obs(adata, sparse):
    """Test add_expr_to_obs for single genes, gene lists, layers and gene symbols."""

    if sparse:
        adata.X = scipy.sparse.csr_matrix(adata.X)
        adata.layers["layer"] = scipy.sparse.csr_matrix(adata.layers["layer"])
    X = np.asarray(adata.X.todense()) if sparse else adata.X

    gene = adata.var.index[0]
    genes3 = list(adata.var.index[:3])

    # single gene: identical to the plain column
    utils.add_expr_to_obs(adata, gene)
    expected_single = adata.X[:, 0].todense().A1 if sparse else X[:, 0]
    assert np.array_equal(adata.obs[gene], expected_single)

    # gene list with default mean
    utils.add_expr_to_obs(adata, genes3, obs_name="score")
    assert np.allclose(adata.obs["score"], X[:, :3].mean(axis=1))

    # gene list with custom function
    utils.add_expr_to_obs(adata, genes3, obs_name="score_sum", fun=np.sum)
    assert np.allclose(adata.obs["score_sum"], X[:, :3].sum(axis=1))

    # layer
    utils.add_expr_to_obs(adata, genes3, obs_name="score_layer", layer="layer")
    assert np.allclose(adata.obs["score_layer"], 2 * adata.obs["score"])

    # gene symbols
    adata.var["sym"] = "s_" + adata.var.index
    utils.add_expr_to_obs(adata, "s_" + gene, gene_symbols="sym")
    assert np.array_equal(adata.obs["s_" + gene], expected_single)


@pytest.mark.parametrize("gene,obs_name", [("invalid", None),
                                           (["invalid"], "score"),
                                           ("list", None)])
def test_add_expr_to_obs_invalid(adata, gene, obs_name):
    """Test add_expr_to_obs raises on missing genes and a list without obs_name."""

    if gene == "list":
        gene = list(adata.var.index[:2])
    elif isinstance(gene, list):
        gene = [adata.var.index[0]] + gene

    with pytest.raises(ValueError):
        utils.add_expr_to_obs(adata, gene, obs_name=obs_name)


def test_add_expr_to_obs_overwrite(adata):
    """Test add_expr_to_obs keeps existing columns unless overwrite=True."""

    genes = list(adata.var.index[:3])
    adata.obs["score"] = np.arange(adata.n_obs, dtype=float)
    original = adata.obs["score"].copy()

    with pytest.raises(ValueError):
        utils.add_expr_to_obs(adata, genes, obs_name="score")
    assert adata.obs["score"].equals(original)

    utils.add_expr_to_obs(adata, genes, obs_name="score", overwrite=True)
    assert np.allclose(adata.obs["score"], adata.X[:, :3].mean(axis=1))


def test_add_expr_to_obs_duplicates(adata, caplog, add_logger_handler):
    """Test add_expr_to_obs warns on duplicated var names and raises on duplicated gene symbols."""

    adata.var["sym"] = ["dup", "dup"] + list(adata.var.index[2:])
    with pytest.raises(ValueError):
        utils.add_expr_to_obs(adata, "dup", gene_symbols="sym")

    adata.var.index = ["dup", "dup"] + list(adata.var.index[2:])
    with add_logger_handler(utils.logger, caplog.handler):
        utils.add_expr_to_obs(adata, "dup")

    assert np.array_equal(adata.obs["dup"], adata.X[:, 0])
    assert any(rec.levelname == "WARNING" and "Using the first match" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("raw", [True, False])
def test_save_and_load_h5ad(adata, raw, caplog, tmp_path, add_logger_handler):
    """Test if h5ad file is saved correctly. Then test loading."""
    path = str(tmp_path / "test.h5ad")

    # add raw layer
    adata = adata.copy()  # copy to avoid overwriting the adata (side-effects)
    if raw:
        adata.raw = adata
    else:
        adata.raw = None

    with add_logger_handler(utils.logger, caplog.handler):
        utils.save_h5ad(adata, path)

        assert os.path.isfile(path)

        loaded = utils.load_h5ad(path)

        assert isinstance(loaded, sc.AnnData)

        # assume the last record is the warning
        log_rec = caplog.records[-1]
        assert raw == (log_rec.levelname == "WARNING" and log_rec.message.startswith("Found AnnData.raw!"))


@pytest.mark.parametrize("key,value,expected", [
    # dict of RGB tuples as stored by palantir.plot.plot_trajectories
    ("palantir_fates_colors", {"2": (0.12156862745098039, 0.4666666666666667, 0.7058823529411765),
                               "3": (1.0, 0.4980392156862745, 0.054901960784313725)}, ["#1f77b4", "#ff7f0e"]),
    # list of RGBA tuples as written by scanpy for a categorical .obs column
    ("group_colors", [(0.1, 0.2, 0.3, 1.0), (0.4, 0.5, 0.6, 1.0)], ["#1a334c", "#668099"]),
    ("alpha_colors", [(0.1, 0.2, 0.3, 0.5)], ["#1a334c"])  # alpha is dropped
])
def test_save_h5ad_colors_to_hex(adata, key, value, expected, tmp_path):
    """Test if matplotlib color values in adata.uns['*_colors'] are converted to hex."""
    path = str(tmp_path / "test.h5ad")

    adata = adata.copy()  # copy to avoid overwriting the adata (side-effects)
    adata.uns[key] = value.copy()  # copy to keep the parametrization untouched

    utils.save_h5ad(adata, path)  # raises IORegistryError as long as the values are tuples

    loaded = utils.load_h5ad(path)

    assert isinstance(loaded.uns[key], dict) == isinstance(value, dict)  # the container shape survives the write

    # save_h5ad converts in place, so the in-memory and the written colors are both expected to be hex
    for colors in [adata.uns[key], loaded.uns[key]]:
        assert color_values(colors) == expected
        assert all(len(color) == 7 and color.startswith("#") for color in color_values(colors))  # 6-digit hex


@pytest.mark.parametrize("key,value", [
    ("hex_colors", ["#1f77b4", "#ff7f0e"]),  # canonical hex is left as is
    ("hexdict_colors", {"a": "#1f77b4"}),
    ("not_a_color_map", [(0.1, 0.2, 0.3)])  # keys not ending in '_colors' are not converted
])
def test_save_h5ad_colors_unchanged(adata, key, value, tmp_path):
    """Test if canonical hex and non-'*_colors' uns entries are left unchanged."""
    path = str(tmp_path / "test.h5ad")

    adata = adata.copy()  # copy to avoid overwriting the adata (side-effects)
    adata.uns[key] = value.copy()  # copy to keep the parametrization untouched

    utils.save_h5ad(adata, path)

    assert adata.uns[key] == value


@pytest.mark.parametrize("key,value", [
    ("bad_colors", [(255, 0, 0)]),  # int RGB is not color like
    ("badstr_colors", {"a": "not-a-color"})
])
def test_save_h5ad_colors_not_color_like(adata, key, value, caplog, tmp_path, add_logger_handler):
    """Test if non-color-like adata.uns['*_colors'] values are skipped with a warning."""
    path = str(tmp_path / "test.h5ad")

    adata = adata.copy()  # copy to avoid overwriting the adata (side-effects)
    adata.uns[key] = value.copy()  # copy to keep the parametrization untouched

    with add_logger_handler(utils.logger, caplog.handler):
        utils.save_h5ad(adata, path)  # must not raise a ValueError from the color conversion

    assert adata.uns[key] == value  # non-color-like values are not converted

    # one warning per uns key, naming that key
    warnings = [log_rec for log_rec in caplog.records if log_rec.levelname == "WARNING"]
    assert len(warnings) == 1 and key in warnings[0].message


def test_save_h5ad_replace_slash(adata, tmp_path):
    """Test if '/' in DataFrame column names is replaced on the caller's adata."""
    path = str(tmp_path / "test.h5ad")

    adata = adata.copy()  # copy to avoid overwriting the adata (side-effects)
    adata.obs["a/b"] = 1
    adata.uns["nested"] = {"table": pd.DataFrame({"a/b": [1, 2]})}

    utils.save_h5ad(adata, path)

    # save_h5ad replaces in place, so the caller's obs and the DataFrame nested in uns are renamed
    assert "a|b" in adata.obs.columns and "a/b" not in adata.obs.columns
    assert list(adata.uns["nested"]["table"].columns) == ["a|b"]


@pytest.fixture(scope="session")
def adata_icxg():
    """Load and returns an cellxgene incompatible anndata object.

    Returns
    -------
    sc.AnnData
        PBMC3k dataset with intentional cellxgene incompatibilities for testing.
    """

    # has .X of type numpy.array
    obj = sc.datasets.pbmc3k_processed()

    # make broken colormap
    obj.obs["broken_louvain"] = obj.obs["louvain"]
    obj.uns["broken_louvain_colors"] = obj.uns["louvain_colors"][1:]

    # make 8-digit hex colors
    obj.uns["louvain_colors"] = [e + "00" for e in obj.uns["louvain_colors"]]

    # add colors that don't match a .obs column
    obj.uns["no_match_colors"] = obj.uns["louvain_colors"]

    # add Int32 column to .obs and .var
    obj.obs["Int32"] = 1
    obj.obs["Int32"] = obj.obs["Int32"].astype("Int32")
    obj.var["Int32"] = 1
    obj.var["Int32"] = obj.var["Int32"].astype("Int32")

    # add layer
    obj.layers["layer"] = obj.X.copy()

    return obj


def test_add_uns_info(adata):
    """Test if add_uns_info works on both string and list keys."""

    utils.add_uns_info(adata, "akey", "info")

    assert "akey" in adata.uns["sctoolbox"]
    assert adata.uns["sctoolbox"]["akey"] == "info"

    utils.add_uns_info(adata, ["upper", "lower"], "info")
    assert "upper" in adata.uns["sctoolbox"]
    assert adata.uns["sctoolbox"]["upper"]["lower"] == "info"

    utils.add_uns_info(adata, ["upper", "lower"], "info2", how="append")
    assert adata.uns["sctoolbox"]["upper"]["lower"] == ["info", "info2"]


@pytest.mark.parametrize("key", ["a", ["a", "b", "c"]])
def test_in_uns(adata, key):
    """Test in_uns success."""
    if isinstance(key, str):
        assert not utils.in_uns(adata, key)

        adata.uns[key] = "placeholder"

        assert utils.in_uns(adata, key)
    else:
        assert not utils.in_uns(adata, ["sctoolbox"] + key)

        utils.add_uns_info(adata=adata, key=key, value="placeholder")

        assert utils.in_uns(adata, ["sctoolbox"] + key)


@pytest.mark.parametrize("key", ["a", ["a", "b", "c"]])
def test_get_uns(adata, key):
    """Test get_uns success."""
    if isinstance(key, str):
        adata.uns[key] = "placeholder"
        res = utils.get_uns(adata, key)
    else:
        utils.add_uns_info(adata=adata, key=key, value="placeholder")
        res = utils.get_uns(adata, ['sctoolbox'] + key)
    assert res == "placeholder"


def test_prepare_for_cellxgene(adata_icxg):
    """Test the prepare_for_cellxgene function."""

    obs_names = list(adata_icxg.obs.columns)
    var_names = list(adata_icxg.var.columns)

    cxg_adata = utils.prepare_for_cellxgene(
        adata_icxg,
        keep_obs=obs_names[1:],
        keep_var=var_names[1:],
        rename_obs={e: e.upper() for e in obs_names[1:]},
        rename_var={e: e.upper() for e in var_names[1:]},
        inplace=False
    )

    # obs are removed
    assert len(obs_names) > len(cxg_adata.obs.columns)

    # obs are renamed
    assert all(e.upper() in cxg_adata.obs.columns for e in obs_names[1:])

    # no Int32 in obs
    assert all(cxg_adata.obs.dtypes != "Int32")

    # var are removed
    assert len(var_names) > len(cxg_adata.var.columns)

    # var are renamed
    assert all(e.upper() in cxg_adata.var.columns for e in var_names[1:])

    # no Int32 in var
    assert all(cxg_adata.var.dtypes != "Int32")

    # .X is sparse float32
    assert scipy.sparse.isspmatrix(cxg_adata.X)
    assert cxg_adata.X.dtype == "float32"

    # broken color mapping is fixed also checks if renaming worked
    assert len(cxg_adata.uns["BROKEN_LOUVAIN_colors"]) == len(set(cxg_adata.obs["BROKEN_LOUVAIN"]))

    # colors are stored as 6-digit hex code
    for key in cxg_adata.uns.keys():
        if key.endswith('colors'):
            assert all(len(c) <= 7 for c in cxg_adata.uns[key])

    # check if redundant colors are deleted
    assert "no_match_colors" not in cxg_adata.uns.keys()


@pytest.mark.parametrize("inplace", [True, False])
@pytest.mark.parametrize("keep_obsm", [["umap", "pca", "tsne"], ["invalid"]])
def test_prepare_cellxgene_emb(adata_icxg, inplace, keep_obsm):
    """Test inplace and embedding check."""
    adata = adata_icxg.copy() if inplace else adata_icxg

    if "invalid" in keep_obsm:
        with pytest.raises(ValueError):
            utils.prepare_for_cellxgene(adata, keep_obsm=keep_obsm)
    else:
        out = utils.prepare_for_cellxgene(
            adata,
            keep_obsm=keep_obsm,
            keep_obs=[adata.obs.columns[0]],
            keep_var=[adata.var.columns[0]],
            inplace=inplace
        )

        if inplace:
            assert len(adata.obs.columns) == 1
            assert len(adata.var.columns) == 1
            assert len(adata_icxg.obs.columns) > 1
            assert len(adata_icxg.var.columns) > 1
        else:
            assert len(out.obs.columns) == 1
            assert len(out.var.columns) == 1
            assert len(adata.obs.columns) > 1
            assert len(adata.var.columns) > 1


def test_prepare_cellxgene_rename_inplace(adata_icxg):
    """Test if rename_obs and rename_var change the caller's adata with inplace=True."""
    adata = adata_icxg.copy()
    obs_names = list(adata.obs.columns)
    var_names = list(adata.var.columns)

    out = utils.prepare_for_cellxgene(
        adata,
        rename_obs={e: e.upper() for e in obs_names},
        rename_var={e: e.upper() for e in var_names},
        inplace=True
    )

    assert out is None
    assert list(adata.obs.columns) == [e.upper() for e in obs_names]
    assert list(adata.var.columns) == [e.upper() for e in var_names]


def test_prepare_cellxgene_delete(adata2):
    """Test delete_obs and delete_var parameters."""
    with pytest.raises(ValueError):
        utils.prepare_for_cellxgene(adata2, delete_obs=[], keep_obs=[])
    with pytest.raises(ValueError):
        utils.prepare_for_cellxgene(adata2, delete_var=[], keep_var=[])

    obs_cols = list(adata2.obs.columns)[:-1]
    var_cols = list(adata2.var.columns)[:-1]
    prepare_out = utils.prepare_for_cellxgene(adata2,
                                              delete_obs=[adata2.obs.columns[-1]],
                                              delete_var=[adata2.var.columns[-1]],
                                              inplace=False)
    assert obs_cols == list(prepare_out.obs.columns)
    assert var_cols == list(prepare_out.var.columns)


@pytest.mark.parametrize("layer", ["layer", None, "invalid"])
def test_prepare_cellxgene_layer(adata_icxg, layer):
    """Test layer parameter."""
    if layer == "invalid":
        with pytest.raises(ValueError):
            utils.prepare_for_cellxgene(adata_icxg, layer=layer)
    else:
        utils.prepare_for_cellxgene(adata_icxg, layer=layer)


@pytest.mark.parametrize("adatas,label", [(["adata1", "adata2"], "list"), ({"a": "adata1", "b": "adata2"}, "dict")])
def test_concadata(adatas, label, request):
    """Test the concadata function."""
    # enable fixture in parametrize https://engineeringfordatascience.com/posts/pytest_fixtures_with_parameterize/
    if isinstance(adatas, list):
        adatas = [request.getfixturevalue(a) for a in adatas]
    elif isinstance(adatas, dict):
        adatas = {k: request.getfixturevalue(v) for k, v in adatas.items()}

    total_obs = sum(a.shape[0] for a in (adatas if label == "list" else adatas.values()))
    total_var = len({v for a in (adatas if label == "list" else adatas.values()) for v in a.var.index})

    result = utils.concadata(adatas, label=label)

    # assert the correct amount of obs
    assert total_obs == result.shape[0]
    # assert the correct amounf of var
    assert total_var == result.shape[1]

    # batch column exists and is correct
    assert label in result.obs.columns
    assert len(set(result.obs[label])) == len(adatas)
    if label == "dict":
        assert all(result.obs[label].isin([k]).any() for k in adatas.keys())


@pytest.mark.parametrize("allow_raw,inplace", [(True, True),
                                               (False, False),
                                               ("raw", False)])
def test_tidy_layer_raw(adata, allow_raw, inplace):
    """Test the 'allow_raw' and 'inplace' parameter."""
    adata_in = adata.copy() if inplace else adata

    adata_out = utils.tidy_layers(adata_in, allow_raw=allow_raw, inplace=inplace)

    # make sure there is a raw in the input
    assert adata_in.raw is not None

    if allow_raw is True:
        assert adata_out is None  # assert no return if inplace
    elif allow_raw is False:
        assert adata_out.raw is None  # is raw deleted?
    elif isinstance(allow_raw, str):
        assert adata_out.raw is None and allow_raw in adata_out.layers  # is raw stored in a new layer?


@pytest.mark.parametrize("rename", [
    {"layer": "new_name"},  # success
    {"layer": "layer"}  # fail (pre-existing layer)
])
def test_tidy_layer_rename(adata, rename):
    """Test the 'rename' parameter."""
    if list(rename.keys())[0] == list(rename.values())[0]:
        with pytest.raises(KeyError):  # fail if a layer with the name already exists
            adata_out = utils.tidy_layers(adata, rename=rename, inplace=False)
    else:
        adata_out = utils.tidy_layers(adata, rename=rename, inplace=False)

        # check that old names don't and new names don't exist in the input
        assert all(layer in adata.layers for layer in rename.keys())
        assert all(new not in adata.layers for new in rename.values())

        # check that old names are removed and replaced with new names
        assert all(layer not in adata_out.layers for layer in rename.keys())
        assert all(new in adata_out.layers for new in rename.values())


@pytest.mark.parametrize("keep_X,replace_X,keep", [
    ("layer", None, "all"),  # fail (pre-existing layer)
    ("x_backup", "layer", "all"),
    ("x_backup", None, ["x_backup"])
])
def test_tidy_layer_keep_and_X(adata, keep_X, replace_X, keep):
    """Test the 'keep_X', 'replace_X', 'keep' parameters."""
    if keep_X in adata.layers:
        with pytest.raises(KeyError):  # fail if a layer with the name already exists
            adata_out = utils.tidy_layers(adata, keep_X=keep_X, replace_X=replace_X, keep=keep, inplace=False)
    else:
        adata_out = utils.tidy_layers(adata, keep_X=keep_X, replace_X=replace_X, keep=keep, inplace=False)

        assert keep_X in adata_out.layers  # assert the new layer is created
        if keep == "all":
            assert len(adata.layers) <= len(adata_out.layers)  # assert that no layers are removed
        else:
            # anndata>=0.13 exposes .X as a spurious None-keyed layer; assert only on real layer names
            real_layers = [layer for layer in adata_out.layers.keys() if layer is not None]
            assert len(real_layers) == len(keep) and all(layer in keep for layer in real_layers)  # assert the correct layers are removed

        if replace_X:
            # assert the original .X is replaced with the right layer
            # this expects dense matrices
            assert not np.array_equal(adata_out.layers[replace_X], adata.X)
            assert np.array_equal(adata_out.layers[replace_X], adata_out.X)

# --------------------------------------------------------------------------
# Test remove_group
# --------------------------------------------------------------------------


@pytest.mark.parametrize("table, col_name, value", [
    ("obs", "group", "C1"),
    ("obs", "group", ["C1", "C2"]),
    ("var", "gene_group", "G1"),
    ("var", "gene_group", ["G1", "G2"]),
    ("obs", "group", None),
    ("var", "gene_group", None),
    ("obs", "group", "nonexistent"),
    ("var", "gene_group", "nonexistent")
])
@pytest.mark.parametrize("inplace, expected_return_type", [
    (True, type(None)),
    (False, sc.AnnData),
])
def test_remove_group(table, col_name, value, inplace, expected_return_type, adata_fun_scope):
    """Test removal of None/single/multiple/all groups from obs/var with inplace=True/False."""
    adata = adata_fun_scope

    # Setup var column if testing var table
    if table == "var":
        n_vars = adata.n_vars
        adata.var["gene_group"] = np.random.choice(["G1", "G2", "G3"], size=n_vars)
        col = adata.var[col_name]
        original_n = adata.n_vars
        value = value if value is not None else adata.var[col_name].unique().tolist()
    else:
        col = adata.obs[col_name]
        original_n = adata.n_obs
        value = value if value is not None else adata.obs[col_name].unique().tolist()

    # Ensure value is always a list for isin()
    values_to_remove = value if isinstance(value, (list, tuple)) else [value]
    n_removed = col.isin(values_to_remove).sum()

    result = utils.remove_group(adata, col_name=col_name, value=value, table=table, inplace=inplace)

    # 1. Check return type
    assert isinstance(result, expected_return_type)

    # 2. Determine which object to inspect
    target = adata if inplace else result

    # 3. Verify specified values are removed
    remaining = getattr(target, table)[col_name].values
    if isinstance(value, str):
        assert value not in remaining
    else:
        assert not any(v in remaining for v in value)

    # 4. Verify shape changes correctly
    if inplace:
        assert (adata.n_obs if table == "obs" else adata.n_vars) == original_n - n_removed
    else:
        # Original object should be untouched
        assert (adata.n_obs if table == "obs" else adata.n_vars) == original_n
        # Returned object should have reduced dimensions
        assert (result.n_obs if table == "obs" else result.n_vars) == original_n - n_removed


@pytest.mark.parametrize("table, col_name, expected_msg", [
    ("obs", "nonexistent_col", "not found in 'obs' table"),
    ("var", "nonexistent_col", "not found in 'var' table"),
])
def test_remove_group_invalid_col_raises(table, col_name, expected_msg, adata):
    """Test that a ValueError is raised when col_name is missing from the specified table."""
    adata = adata.copy()
    with pytest.raises(ValueError, match=expected_msg):
        utils.remove_group(adata, col_name=col_name, value="C1", table=table)
