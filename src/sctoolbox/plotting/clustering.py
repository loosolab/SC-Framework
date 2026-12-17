"""Functions for plotting clustering results e.g. UMAPs colored by clusters."""

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import muon as mu

from beartype import beartype
from beartype.typing import Literal, Tuple, Optional, Any

import sctoolbox.tools as tools
import sctoolbox.utils as utils
import sctoolbox.utils.decorator as deco
from sctoolbox.plotting.general import _save_figure, plot_heatmap
from sctoolbox._settings import settings
logger = settings.logger


@deco.log_anndata
@beartype
def search_clustering_parameters(adata: sc.AnnData | mu.MuData,
                                 method: Literal["leiden"] = "leiden",
                                 resolution_range: Tuple[float | int, float | int, float | int] = (0.1, 1, 0.1),
                                 embedding: str = "X_umap",
                                 ncols: int = 3,
                                 verbose: bool = True,
                                 save: Optional[str] = None,
                                 report: bool = False,
                                 **kwargs: Any) -> np.ndarray[tuple[int, ...], np.dtype[Axes]]:
    """
    Plot a grid of different resolution parameters for clustering.

    Parameters
    ----------
    adata : sc.AnnData
        Annotated data matrix object.
    method : str, default: "leiden"
        Clustering method to use. Can currently only be 'leiden'.
    resolution_range : Tuple[float | int, float | int, float | int], default: (0.1, 1, 0.1)
        Range of 'resolution' parameter values to test. Must be a tuple in the form (min, max, step).
    embedding : str, default: "X_umap".
        Embedding method to use. Must be a key in adata.obsm. If not, will try to use f"X_{embedding}".
    ncols : int, default: 3
        Number of columns in the grid.
    verbose : bool, default: True
        Print progress to console.
    save : Optional[str], default None
        Path to save figure.
    report : bool, default False
        Whether to add information to the method report. Ignored if `sctoolbox.settings.report_dir` is not set.
    **kwargs : Any
        Keyword arguments to be passed to sc.pl.embedding.

    Returns
    -------
    axarr : np.ndarray[tuple[int, ...], np.dtype[Axes]]
        Array of axes objects containing the plot(s).

    Raises
    ------
    ValueError
        If step is lager than max - min
    KeyError
        If embedding is not found in adata.obsm.

    Examples
    --------
    .. plot::
        :context: close-figs

        pl.clustering.search_clustering_parameters(adata, method='leiden', resolution_range=(0.1, 2, 0.2), embedding='X_umap', ncols=3, verbose=True, save=None)
    """

    # Check validity of parameters
    res_min, res_max, res_step = resolution_range
    if res_step > res_max - res_min:
        raise ValueError("'step' of resolution_range is larger than 'max' - 'min'. Please adjust.")

    # Check that coordinates for embedding is available in .obsm
    if embedding not in adata.obsm:
        embedding = f"X_{embedding}"
        if embedding not in adata.obsm:
            raise KeyError(f"The embedding '{embedding}' was not found in adata.obsm. Please adjust this parameter.")

    # Check that method is valid
    if method == "leiden":
        # set future defaults to omit warning
        def cl_function(*args: Any, **kwargs: Any) -> None:
            sc.tl.leiden(*args, **kwargs, flavor="igraph", n_iterations=2)

    # Setup parameters to loop over
    res_min, res_max, res_step = resolution_range
    resolutions = np.arange(res_min, res_max, res_step)
    resolutions = np.around(resolutions, 2)

    # Figure with given number of cols
    ncols = min(ncols, len(resolutions))  # number of resolutions caps number of columns
    nrows = int(np.ceil(len(resolutions) / ncols))
    fig, axarr = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    axarr = np.array(axarr).reshape((-1, 1)) if ncols == 1 else axarr  # reshape 1-column array
    axarr = np.array(axarr).reshape((1, -1)) if nrows == 1 else axarr  # reshape 1-row array

    axes = axarr.flatten()

    for i, res in enumerate(resolutions):

        if verbose is True:
            logger.info(f"Plotting umap for resolution={res} ({i + 1} / {len(resolutions)})")

        # Run clustering
        key_added = method + "_" + str(round(res, 2))
        cl_function(adata, resolution=res, key_added=key_added)
        adata.obs[key_added] = utils.tables.rename_categories(adata.obs[key_added])  # rename to start at 1
        n_clusters = adata.obs[key_added].nunique()

        # Plot embedding
        title = f"Resolution: {res} (clusters: {n_clusters})\ncolumn name: {key_added}"
        sc.pl.embedding(adata, embedding, color=key_added, ax=axes[i], legend_loc="on data", title=title, show=False, **kwargs)

    # Hide plots not filled in
    for ax in axes[len(resolutions):]:
        ax.axis('off')

    plt.tight_layout()
    _save_figure(save)

    if settings.report_dir and report:
        utils.io.update_yaml(
            d={
                "cluster_name": method,
                "cluster_cite": "Traag et al., https://arxiv.org/abs/1810.08473" if method == "leiden" else "Blondel et al., http://dx.doi.org/10.1088/1742-5468/2008/10/P10008"
            },
            yml="method.yml",
            path_prefix="report"
        )

    return axarr


@deco.log_anndata
@beartype
def marker_gene_clustering(adata: sc.AnnData,
                           groupby: str,
                           marker_genes_dict: dict[str, list[str]],
                           show_umap: bool = True,
                           save: Optional[str] = None,
                           figsize: Optional[Tuple[float | int, float | int]] = None,
                           **kwargs: Any) -> np.ndarray[tuple[int, ...], np.dtype[Axes]]:
    """
    Plot an overview of marker genes and clustering.

    Parameters
    ----------
    adata : sc.AnnData
        Annotated data matrix.
    groupby : str
        Key in `adata.obs` for which to plot the clustering.
    marker_genes_dict : dict[str, list[str]]
        Dictionary of marker genes to plot. Keys are the names of the groups and values are lists of marker genes.
    show_umap : bool, default: True
        Whether to show a UMAP plot on the left.
    save : Optional[str], default: None
        If given, save the figure to this path.
    figsize : Tuple[float | int, float | int], default: None
        Size of the figure. If `None`, use default size.
    **kwargs : Any
        Keyword arguments to be passed to sc.pl.dotplot.

    Returns
    -------
    axarr : np.ndarray[tuple[int, ...], np.dtype[Axes]]
        Array of axes objects containing the plot(s).

    Examples
    --------
    .. plot::
        :context: close-figs

        marker_genes_dict = {"S": ["PCNA"], "G2M": ["HMGB2"]}

        pl.clustering.marker_gene_clustering(adata, "phase", marker_genes_dict, show_umap=True, save=None, figsize=None)
    """

    i = 0
    if show_umap:
        figsize = (12, 6) if figsize is None else figsize
        fig, axarr = plt.subplots(1, 2, figsize=figsize, gridspec_kw={'width_ratios': [1, 2]})

        # Plot UMAP colored by groupby on the left
        sc.pl.umap(adata, color=groupby, ax=axarr[0], legend_loc="on data", show=False)
        axarr[i].set_aspect('equal')
        i += 1

    else:
        figsize = (6, 6) if figsize is None else figsize
        fig, axarr = plt.subplots(1, 1, figsize=figsize)
        axarr = np.array([axarr])  # Make sure axarr can be indexed

    # Make sure all genes are in the data
    marker_genes_dict = utils.checker.check_marker_lists(adata, marker_genes_dict)

    # Plot marker gene expression on the right
    ax = sc.pl.dotplot(adata, marker_genes_dict, groupby=groupby, show=False, dendrogram=True, ax=axarr[i], **kwargs)
    ax["mainplot_ax"].set_ylabel(groupby)
    ax["mainplot_ax"].set_xticklabels(ax["mainplot_ax"].get_xticklabels(), ha="right", rotation=45)

    for text in ax["gene_group_ax"]._children:
        text._rotation = 45
        text._horizontalalignment = "left"

    fig.tight_layout()
    plt.subplots_adjust(wspace=0.2)

    # Save figure
    _save_figure(save)

    return axarr


@deco.log_anndata
@beartype
def annotation_crosstab(adata: sc.AnnData,
                        column1: str,
                        column2: str,
                        ax: Optional[Axes] = None,
                        cmap: str = "Reds",
                        x_label: Optional[str] = None,
                        y_label: Optional[str] = None,
                        save: Optional[str] = None,
                        report: Optional[str] = None) -> Axes:
    """
    Plot a heatmap of the fraction of cells per label of one annotation assigned to each label of another annotation.

    Only cells where both columns are not NaN are used. Each row (label of column1) sums to 1.
    The adjusted Rand index (ARI) of the two annotations is shown as the title.

    Parameters
    ----------
    adata : sc.AnnData
        Annotated data matrix object.
    column1 : str
        Name of the adata.obs column shown as rows.
    column2 : str
        Name of the adata.obs column shown as columns.
    ax : Optional[Axes], default None
        Axes to plot on. If None, a new figure is created.
    cmap : str, default "Reds"
        Color map of the heatmap.
    x_label : Optional[str], default None
        Label for the x-axis of the plot. If None, column2 is used.
    y_label : Optional[str], default None
        Label for the y-axis of the plot. If None, column1 is used.
    save : Optional[str], default None
        Path to save the figure.
    report : Optional[str], default None
        Name of the output file used for report creation, e.g. "crosstab.png". Will be silently skipped if `sctoolbox.settings.report_dir` is None.

    Returns
    -------
    Axes
        Axes object containing the heatmap.

    Examples
    --------
    .. plot::
        :context: close-figs

        pl.clustering.annotation_crosstab(adata, "louvain", "bulk_labels")
    """

    ari = tools.celltype_annotation.compare_annotations(adata, [column1, column2]).iloc[0, 1]

    labels = adata.obs[[column1, column2]].dropna()
    crosstab = pd.crosstab(labels[column1], labels[column2], normalize="index")

    ax = plot_heatmap(crosstab, ax=ax, cmap=cmap, vmin=0.0, vmax=1.0, title=f"ARI = {ari:.2f}",
                      x_label=x_label or column2, y_label=y_label or column1, save=save)

    # report
    if settings.report_dir and report:
        _save_figure(report, report=True)

    return ax
