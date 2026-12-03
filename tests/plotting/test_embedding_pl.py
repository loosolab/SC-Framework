"""Test plotting functions."""

import pytest
import sctoolbox.plotting.embedding as pl
import scanpy as sc
import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from beartype.roar import BeartypeCallHintParamViolation
from scipy.sparse import issparse

# Prevent figures from being shown, we just check that they are created
plt.switch_backend("Agg")


# ------------------------------ TESTS --------------------------------- #


def test_sc_colormap():
    """Test whether sc_colormap returns a colormap."""

    cmap = pl.sc_colormap()
    assert isinstance(cmap, matplotlib.colors.ListedColormap)


@pytest.mark.parametrize("how", ["vertical", "horizontal"])
def test_flip_embedding(adata_fun_scope, how):
    """Test flip_embedding success."""
    tmp = adata_fun_scope.copy()
    key = "X_umap"
    pl.flip_embedding(adata_fun_scope, key=key, how=how)

    if how == "vertical":
        assert all(adata_fun_scope.obsm[key][:, 1] == -tmp.obsm[key][:, 1])
    elif how == "horizontal":
        assert all(adata_fun_scope.obsm[key][:, 0] == -tmp.obsm[key][:, 0])


@pytest.mark.parametrize("kwargs,exception", [
    ({"how": "invalid"}, BeartypeCallHintParamViolation),
    ({"key": "invalid"}, KeyError),
])
def test_invalid_flip_embedding(adata, kwargs, exception):
    """Test flip_embedding failure."""
    with pytest.raises(exception):
        pl.flip_embedding(adata, **kwargs)


@pytest.mark.parametrize("color, label", [
    ("louvain", "clust_label"),  # categorical -> has legend
    ("qc_float", "label")  # sequential -> no legend (colorbar instead)
])
def test_add_legend_ax(adata, color, label):
    """Test _add_legend_ax."""
    _, ax = plt.subplots()

    assert len(ax.figure.axes) == 1

    sc.pl.embedding(adata, basis="X_umap", color=color, colorbar_loc=None, ax=ax, show=False)
    if pl._add_legend_ax(ax, ax_label=label):
        assert len(ax.figure.axes) == 2
        assert ax.figure.axes[-1].get_label() == label
    else:
        assert len(ax.figure.axes) == 1


@pytest.mark.parametrize("kwargs", [{"show_title": True, "show_contour": True, "components": "1,2"},
                                    {"show_title": False, "show_contour": False, "components": ["1,2", "2,3"]}])
@pytest.mark.parametrize("style", ["dots", "density", "hexbin"])
def test_embedding(adata, style, kwargs, assert_axes_array):
    """Assert embedding works and returns Axes object."""

    # Collect test colors
    colors = ["qcvar1"]   # continuous obs variable
    colors.append(adata.var.index[0])  # continuous gene variable
    colors.append(None)          # no color / density plot
    if style != "hexbin":
        colors.append("louvain")  # categorical obs variable; only available for dots/density

    # call plot_embedding
    axes_list = pl.plot_embedding(adata, color=colors, style=style, **kwargs)

    # Assert number of plots
    components = kwargs.get("components", "1,2")
    n_components = 1 if isinstance(components, str) else len(components)
    assert len(axes_list) == len(colors) * n_components

    assert_axes_array(axes_list)


def test_embedding_single(adata, assert_axes_array):
    """Test that embedding works with single color."""
    axarr = pl.plot_embedding(adata, color="qcvar1")

    assert_axes_array(axarr)


def test_embedding_error(adata):
    """Test that embedding raises error for invalid input."""
    with pytest.raises(ValueError):
        pl.plot_embedding(adata, components="3,4")


@pytest.mark.parametrize("top_n, x, style", [(None, True, "dots"), (3, None, "hexbin")])
def test_feature_per_group(adata, x, top_n, style, assert_axes_array):
    """Test the feature_per_group plot."""
    if x:
        x = adata.var.index[:3].tolist()

    axs = pl.feature_per_group(adata=adata,
                               y="louvain",
                               x=x,
                               top_n=top_n,
                               style=style)

    assert_axes_array(axs.flatten())


def test_feature_per_group_gene_symbols(adata_fun_scope, assert_axes_array):
    """Test the feature_per_group plot with duplicated gene_symbols."""
    adata_fun_scope.var["sym"] = ["dup", "dup"] + adata_fun_scope.var_names[2:].tolist()

    axs = pl.feature_per_group(adata=adata_fun_scope,
                               y="louvain",
                               x=["dup_1", adata_fun_scope.var_names[2]],
                               gene_symbols="sym")

    assert_axes_array(axs.flatten())


@pytest.mark.parametrize("top_n, x, y", [
    (None, None, "clustering"),  # neither top_n nor x set
    (3, True, "clustering"),  # both top_n and x set
    (3, None, "cat")  # y and top_n ranks don't match
])
def test_feature_per_group_fail(adata, top_n, x, y):
    """Test the feature_per_group errors."""
    if x:
        x = adata.var.index[:3].tolist()

    with pytest.raises(ValueError):
        _ = pl.feature_per_group(adata=adata,
                                 y=y,
                                 x=x,
                                 top_n=top_n)


@pytest.mark.parametrize("features, fname, keep_score", [
    (["invalid"], "", False),  # invalid feature
    ([], "invalid", False),  # invalid fname
    ([], "Feature set", True),  # keep score
    ([], "Feature set", False),  # don't keep score
])
def test_agg_feature_embedding(adata_fun_scope, features, fname, keep_score):
    """Test the agg_feature_embedding function."""
    feat_set = features + list(adata_fun_scope.var.index[:3])

    if "invalid" in feat_set or fname == "invalid":
        if "invalid" in feat_set:
            assert features[0] not in adata_fun_scope.var.index
        elif fname == "invalid":
            fname = adata_fun_scope.obs.columns[0]
            original = adata_fun_scope.obs[fname].copy()

        with pytest.raises(ValueError):
            pl.agg_feature_embedding(adata_fun_scope, features=feat_set, fname=fname)

        if features == []:
            # the pre-existing column survives with its original values
            assert fname in adata_fun_scope.obs.columns
            assert adata_fun_scope.obs[fname].equals(original)
    else:
        # make sure the column is not yet present
        assert fname not in adata_fun_scope.obs.columns

        pl.agg_feature_embedding(adata_fun_scope, features=feat_set, fname=fname, keep_score=keep_score)

        assert (fname in adata_fun_scope.obs.columns) == keep_score


def test_agg_feature_embedding_overwrite(adata_fun_scope):
    """Test agg_feature_embedding with an existing fname."""
    feat_set = list(adata_fun_scope.var.index[:3])
    fname = adata_fun_scope.obs.columns[0]
    original = adata_fun_scope.obs[fname].copy()

    # default overwrite=False raises and keeps the column
    with pytest.raises(ValueError):
        pl.agg_feature_embedding(adata_fun_scope, features=feat_set, fname=fname, keep_score=False)
    assert adata_fun_scope.obs[fname].equals(original)

    # invalid feature with overwrite=True raises and keeps the column
    with pytest.raises(ValueError):
        pl.agg_feature_embedding(adata_fun_scope, features=feat_set + ["invalid"], fname=fname, overwrite=True)
    assert adata_fun_scope.obs[fname].equals(original)

    # overwrite=True, keep_score=True stores the new score
    pl.agg_feature_embedding(adata_fun_scope, features=feat_set, fname=fname, overwrite=True, keep_score=True)
    matrix = adata_fun_scope[:, feat_set].X
    if issparse(matrix):
        matrix = matrix.toarray()
    np.testing.assert_allclose(adata_fun_scope.obs[fname].to_numpy(dtype=float), np.mean(matrix, axis=1))

    # overwrite=True, keep_score=False removes the column
    pl.agg_feature_embedding(adata_fun_scope, features=feat_set, fname=fname, overwrite=True, keep_score=False)
    assert fname not in adata_fun_scope.obs.columns


def test_agg_feature_embedding_gene_symbols(adata_fun_scope):
    """Test agg_feature_embedding with gene_symbols."""
    var_names = adata_fun_scope.var_names
    sym = ("s_" + var_names).to_numpy(dtype=object, copy=True)
    sym[0] = sym[1] = "dup"
    adata_fun_scope.var["sym"] = sym
    sym_copy = adata_fun_scope.var["sym"].copy()
    fname = "Feature set"

    pl.agg_feature_embedding(adata_fun_scope, features=["dup_1", "s_" + var_names[2]],
                             gene_symbols="sym", fname=fname, keep_score=True)

    assert fname in adata_fun_scope.obs.columns
    matrix = adata_fun_scope[:, [var_names[1], var_names[2]]].X
    if issparse(matrix):
        matrix = matrix.toarray()
    np.testing.assert_allclose(adata_fun_scope.obs[fname].to_numpy(dtype=float), np.mean(matrix, axis=1))
    assert adata_fun_scope.var["sym"].equals(sym_copy)

    with pytest.raises(ValueError):
        pl.agg_feature_embedding(adata_fun_scope, features=["unknown_symbol"], gene_symbols="sym",
                                 fname="other", keep_score=True)


def test_search_umap_parameters(adata):
    """Test if search_umap_parameters returns an array of axes."""

    axarr = pl.search_umap_parameters(adata, color="condition",
                                      min_dist_range=(0.1, 0.3, 0.1),
                                      spread_range=(2.0, 3.0, 0.5))
    assert isinstance(axarr, np.ndarray)
    assert axarr.shape == (2, 2)


def test_search_tsne_parameters(adata):
    """Test if search_tsne_parameters returns an array of axes."""

    axarr = pl.search_tsne_parameters(adata, color="condition",
                                      learning_rate_range=(100, 300, 100),
                                      perplexity_range=(20, 30, 5))
    assert isinstance(axarr, np.ndarray)
    assert axarr.shape == (2, 2)


def test_invalid_method_search_dim_red_parameter(adata):
    """Test if error is raised for invalid method."""
    with pytest.raises(BeartypeCallHintParamViolation):
        pl._search_dim_red_parameters(adata, color="condition",
                                      method="invalid")


@pytest.mark.parametrize("min_dist_range,spread_range", [
    ((0.1, 0.2, 0.1, 0.1), (2.0, 3.0, 0.5)),  # invalid min_dist_range: wrong tuple length
    ((0.1, 0.2, 0.3), (2.0, 3.0, 0.5)),        # invalid min_dist_range: step > max-min
    ((0.1, 0.3, 0.1), (0.1, 0.2, 0.1, 0.1)),  # invalid spread_range: wrong tuple length
    ((0.1, 0.3, 0.1), (0.1, 0.2, 0.3)),        # invalid spread_range: step > max-min
])
def test_search_dim_red_parameters_ranges(adata, min_dist_range, spread_range):
    """Test that invalid ranges raise ValueError."""
    with pytest.raises((BeartypeCallHintParamViolation, ValueError)):
        pl._search_dim_red_parameters(adata, method="umap",
                                      color="condition",
                                      min_dist_range=min_dist_range,
                                      spread_range=spread_range)


@pytest.mark.parametrize("embedding", ["pca", "umap", "tsne"])
def test_plot_group_embeddings(request, adata, embedding):
    """Test if plot_group_embeddings runs through."""

    # plot_group_embeddings uses sc.pl.tsne, which needs a precomputed X_tsne
    if embedding == "tsne":
        adata = request.getfixturevalue("adata_tsne")

    axarr = pl.plot_group_embeddings(adata, groupby="condition",
                                     embedding=embedding, ncols=2)

    assert axarr.shape == (2, 2)


@pytest.mark.parametrize("embedding, var_list", [("pca", "list"),
                                                 ("umap", "condition"),
                                                 ("tsne", "list")])
def test_compare_embeddings(request, adata, embedding, var_list):
    """Test if compare_embeddings runs through."""

    # compare_embeddings uses sc.pl.tsne, which needs a precomputed X_tsne
    if embedding == "tsne":
        adata = request.getfixturevalue("adata_tsne")

    adata_cp = adata.copy()

    # check that function can deal with missing vars
    adata_cp.obs = adata_cp.obs.drop(columns=["condition"])

    adata_list = [adata, adata_cp]
    if var_list == "list":
        # notfound will be excluded
        var_list = [adata.var.index[0], "condition", "notfound"]
        res = (2, 2)
    else:
        res = (1, 2)
    axarr = pl.compare_embeddings(adata_list, var_list, embedding=embedding)

    assert axarr.shape == res


def test_invalid_var_list_compare_embeddings(adata):
    """Test if compare_embeddings raises error."""
    with pytest.raises(ValueError):
        adata_cp = adata.copy()
        adata_list = [adata, adata_cp]
        pl.compare_embeddings(adata_list, ["invalid_1", "invalid_2"],
                              embedding="umap")


@pytest.mark.parametrize("n, res", [(500, 12), (1000, 8),
                                    (5000, 8), (10000, 3), (20000, 3)])
def test_get_3d_dotsize(n, res):
    """Test _get_3d_dotsize success."""
    assert pl._get_3d_dotsize(int(n)) == res


@pytest.mark.parametrize("color", ["<GENE_0>", "louvain", "qc_float"])
def test_plot_3D_UMAP(adata, color, tmp_path):
    """Test if 3d plot is written to html."""
    color = adata.var_names[0] if color == "<GENE_0>" else color
    save_path = tmp_path / "3D_test"
    pl.plot_3D_UMAP(adata, color=color, save=str(save_path))
    assert save_path.with_suffix(".html").is_file()


def test_invalid_color_plot_3D_UMAP(adata):
    """Test if plot_3D_UMAP return KeyError if color parameter cannot be found in adata."""
    with pytest.raises(KeyError):
        pl.plot_3D_UMAP(adata, color="invalid", save="3D_test")


@pytest.mark.parametrize("n_markers", [1, 2])
def test_umap_marker_overview(adata, n_markers):
    """Test umap_marker_overview."""
    genes = adata.var_names[:n_markers].tolist()
    marker = genes[0] if len(genes) == 1 else genes
    axes_list = pl.umap_marker_overview(adata, marker)

    assert isinstance(axes_list, list)
    assert isinstance(axes_list[0], matplotlib.axes.Axes)


def test_anndata_overview(adata_tsne, tmp_path):
    """Test anndata_overview success and file generation."""
    # requires data with precomputed tsne and umap
    adata = adata_tsne
    adatas = {"raw": adata, "corrected": adata}
    tmp_file = str(tmp_path / "output.pdf")

    assert not os.path.exists(tmp_file)

    pl.anndata_overview(
        adatas=adatas,
        color_by=list(adata.obs.columns) + [adata.var_names.tolist()[0]],
        plots=["PCA", "PCA-var", "UMAP", "tSNE", "LISI"],
        figsize=None,
        output=None,
        dpi=300
    )

    assert not os.path.exists(tmp_file)

    pl.anndata_overview(
        adatas=adatas,
        color_by=list(adata.obs.columns),
        plots=["PCA"],
        figsize=None,
        output=tmp_file,
        dpi=300
    )

    assert os.path.exists(tmp_file)


@pytest.mark.parametrize("color_by,exception,match", [
    (None, BeartypeCallHintParamViolation, None),  # no input
    ("<INVALID_COL>", ValueError, "Couldn't find column"),  # wrong input
])
def test_anndata_overview_fail_color_by(adata, color_by, exception, match):
    """Test invalid color_by inputs."""
    adatas = {"raw": adata}

    if color_by == "<INVALID_COL>":
        color_by = "-".join(list(adata.obs.columns)) + "-invalid"

    with pytest.raises(exception, match=match):
        pl.anndata_overview(adatas=adatas, color_by=color_by, plots=["PCA"],
                            figsize=None, output=None, dpi=300)


def test_anndata_overview_fail(adata, adata_fun_scope):
    """Test invalid parameter inputs."""
    adatas_invalid = {"raw": adata, "invalid": "Not an anndata"}
    adata_fun_scope.obs = adata_fun_scope.obs.drop(["LISI_score_pca"], axis=1)
    adatas = {"raw": adata_fun_scope}

    # invalid datatype
    with pytest.raises(ValueError, match="All items in 'adatas'"):
        pl.anndata_overview(
            adatas=adatas_invalid,
            color_by=list(adata.obs.columns) + [adata.var_names.tolist()[0]],
            plots=["PCA"],
            figsize=None,
            output=None,
            dpi=300
        )

    # Missing LISI score
    with pytest.raises(ValueError, match="No LISI scores found"):
        pl.anndata_overview(
            adatas=adatas,
            color_by=list(adata_fun_scope.obs.columns) + [adata_fun_scope.var_names.tolist()[0]],
            plots=["LISI"],
            figsize=None,
            output=None,
            dpi=300
        )


@pytest.mark.parametrize("plots,exception", [
    (None, BeartypeCallHintParamViolation),  # no input
    (["PCA", "invalid"], (BeartypeCallHintParamViolation, ValueError)),  # wrong input
])
def test_anndata_overview_fail_plots(adata, plots, exception):
    """Test invalid plots inputs."""
    adatas = {"raw": adata}

    with pytest.raises(exception):
        pl.anndata_overview(adatas=adatas, color_by=list(adata.obs.columns),
                            plots=plots, figsize=None, output=None, dpi=300)


@pytest.mark.parametrize("selected", [None, [1, 2, 3], [2, 4, 6]])
def test_plot_pca_variance(adata, selected):
    """Test if Axes object is returned."""
    ax = pl.plot_pca_variance(adata, selected=selected)
    assert isinstance(ax, matplotlib.axes.Axes)


@pytest.mark.parametrize("kwargs,exception,match", [
    ({"method": "invalid"}, KeyError, "The given method"),
    ({"ax": "invalid"}, BeartypeCallHintParamViolation, None),
])
def test_plot_pca_variance_fail(adata, kwargs, exception, match):
    """Test if function fails on invalid parameters."""
    with pytest.raises(exception, match=match):
        pl.plot_pca_variance(adata, **kwargs)


@pytest.mark.parametrize("kwargs", [{"which": "var", "method": "spearmanr"},
                                    {"basis": "umap", "method": "pearsonr"},
                                    {"basis": "umap", "plot_values": "pvalues"}])
def test_plot_pca_correlation(adata, kwargs):
    """Test if Axes object is returned without error."""

    ax = pl.plot_pca_correlation(adata, title="Title", **kwargs)
    assert isinstance(ax, matplotlib.axes.Axes)


@pytest.mark.parametrize("kwargs", [{"basis": "umap", "which": "var"},  # var is only available for pca coordinates
                                    {"basis": "invalid"},
                                    {"method": "invalid"},
                                    {"which": "invalid"}])
def test_plot_pca_correlation_fail(adata, kwargs):
    """Test that an exception is raised upon error."""

    with pytest.raises((BeartypeCallHintParamViolation, KeyError, ValueError)):
        pl.plot_pca_correlation(adata, **kwargs)
