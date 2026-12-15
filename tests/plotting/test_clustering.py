"""Tests for clustering plotting functions."""

import pytest
import sctoolbox.plotting.clustering as pl
import numpy as np
from matplotlib.axes import Axes

from beartype.roar import BeartypeCallHintParamViolation
from sctoolbox import settings


# ------------------------------ TESTS --------------------------------- #


@pytest.mark.parametrize("method", ["leiden"])
def test_search_clustering_parameters(adata, method):
    """Test if search_clustering_parameters returns an array of axes."""

    axarr = pl.search_clustering_parameters(adata, method=method,
                                            resolution_range=(0.1, 0.31, 0.1),
                                            ncols=2)
    assert isinstance(axarr, np.ndarray)
    assert axarr.shape == (2, 2)


def test_wrong_embedding_search_clustering_parameters(adata):
    """Test if search_cluster_parameters raises error."""
    with pytest.raises(KeyError):
        pl.search_clustering_parameters(adata, embedding="Invalid")


def test_search_clustering_parameters_errors(adata):
    """Test if search_clustering_parameters raises error."""

    with pytest.raises(ValueError):
        pl.search_clustering_parameters(adata, resolution_range=(0.1, 0.2, 0.3),
                                        method="leiden")


@pytest.mark.parametrize("resolution_range,method", [
    ((0.1, 0.3, 0.1, 0.3), "leiden"),   # invalid tuple length
    ((0.1, 0.3, 0.1), "unknown"),        # invalid method
])
def test_search_clustering_parameters_beartype(adata, resolution_range, method):
    """Test if beartype checks for tuple length."""
    with pytest.raises(BeartypeCallHintParamViolation):
        pl.search_clustering_parameters(adata, resolution_range=resolution_range, method=method)


@pytest.mark.parametrize("show_umap", [True, False])
def test_marker_gene_clustering(adata, show_umap, assert_axes_array):
    """Test marker_gene_clustering."""

    marker_dict = {"Celltype A": list(adata.var.index[:3]),
                   "Celltype B": list(adata.var.index[-2:])}

    axes_list = pl.marker_gene_clustering(adata, "condition",
                                          marker_dict, show_umap=show_umap)
    assert_axes_array(axes_list)


def test_annotation_crosstab(adata, tmp_path, monkeypatch):
    """Test annotation_crosstab on a renamed copy of an annotation and its save/report files."""

    adata = adata.copy()
    adata.obs["louvain_renamed"] = adata.obs["louvain"].map(lambda c: f"type_{c}")

    monkeypatch.setattr(settings, "figure_dir", str(tmp_path / "figures"))
    monkeypatch.setattr(settings, "figure_prefix", "")
    monkeypatch.setattr(settings, "report_dir", str(tmp_path / "report"))

    ax = pl.annotation_crosstab(adata, "louvain", "louvain_renamed", save="crosstab.pdf", report="x.png")

    assert isinstance(ax, Axes)
    assert ax.get_title() == "ARI = 1.00"
    assert ax.collections[0].get_cmap().name == "Reds"
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("louvain_renamed", "louvain")
    assert (tmp_path / "figures" / "crosstab.pdf").exists()
    assert (tmp_path / "report" / "x.png").exists()

    ax = pl.annotation_crosstab(adata, "louvain", "louvain_renamed", x_label="Method B", y_label="Method A")
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("Method B", "Method A")

    with pytest.raises(ValueError, match="duplicate"):
        pl.annotation_crosstab(adata, "louvain", "louvain")
