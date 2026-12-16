"""Module for general celltype annotation."""
import sys
import numpy as np
import pandas as pd
import importlib_resources
import copy
import subprocess
import tempfile
import scanpy as sc
from pathlib import Path
from scipy.sparse import issparse

from beartype import beartype
from beartype.typing import Optional, Any, Literal

import sctoolbox.utils as utils
import sctoolbox.utils.decorator as deco
from sctoolbox._settings import settings
logger = settings.logger


#####################################################################
#                 Celltypes loaded from cellxgene                   #
#####################################################################


@deco.log_anndata
@beartype
def add_cellxgene_annotation(adata: sc.AnnData, csv: str) -> None:
    """
    Add columns from cellxgene annotation to the adata .obs table.

    Parameters
    ----------
    adata : sc.AnnData
        Adata object to add annotations to.
    csv : str
        Path to the annotation file from cellxgene containing cell annotation.
    """

    anno_table = pd.read_csv(csv, sep=",", comment='#')
    anno_table = anno_table.set_index("index")
    anno_name = anno_table.columns[-1]
    adata.obs.loc[anno_table.index, anno_name] = anno_table[anno_name].astype('category')


#####################################################################
#              Predict cell types from marker genes dict            #
#####################################################################


@deco.log_anndata
@beartype
def get_celltype_assignment(adata: sc.AnnData,
                            clustering: str,
                            marker_genes_dict: dict[str, list[str]],
                            column_name: str = "celltype") -> dict[str, str]:
    """
    Get cell type assignment based on marker genes.

    TODO make this more robust

    Parameters
    ----------
    adata : sc.AnnData
        Anndata object containing raw counts.
    clustering : str
        Name of clustering column to use for cell type assignment.
    marker_genes_dict : dict[str, list[str]]
        Dictionary containing cell type names as keys and lists of marker genes as values.
    column_name : str, default: "celltype"
        Name of column to add to adata.obs containing cell type assignment.

    Returns
    -------
    dict[str, str]
        Returns a dictionary with cluster-to-celltype mapping (key: cluster name, value: cell type)
        Also adds the cell type assignment to adata.obs[<column_name>] in place.
    """

    # if column_name in adata.obs.columns:
    #    raise ValueError("Column name already exists in adata.obs. Please set a different name using 'column_name'.")

    marker_genes_list = [[gene] if isinstance(gene, str) else gene for gene in marker_genes_dict.values()]
    marker_genes_list = sum(marker_genes_list, [])
    sub = adata[:, marker_genes_list]

    # Get long marker genes table
    markers = []
    for celltype, gene_list in marker_genes_dict.items():
        for gene in gene_list:
            markers.append({"celltype": celltype, "gene": gene})

    marker_genes_table = pd.DataFrame(markers)

    # Get pseudobulk table
    table = utils.bioutils.pseudobulk_table(sub, clustering)
    table.index.name = "genes"
    table = table.reset_index()

    table_long = table.melt(id_vars=["genes"], var_name=clustering)
    table_long.sort_values("value", ascending=False)

    table_long = table_long.merge(marker_genes_table, left_on="genes", right_on="gene")
    table_long = table_long.drop(columns="gene")

    cluster2celltype = {}
    celltype_count = {}
    for idx, sub in table_long.groupby(clustering):
        mu = sub.groupby("celltype").mean(numeric_only=True).sort_values("value", ascending=False)
        cluster2celltype[idx] = mu.index[0]

    # Make unique
    celltype_count = {}
    celltypes = list(cluster2celltype.values())
    for cluster in cluster2celltype:
        celltype = cluster2celltype[cluster]
        celltype_count[celltype] = celltype_count.get(celltype, 0) + 1

        if celltypes.count(celltype) > 1:
            cluster2celltype[cluster] = f"{celltype} {celltype_count[celltype]}"

    # Add assigned celltype to adata.obs
    table = pd.DataFrame().from_dict(cluster2celltype, orient="index")
    table.columns = [column_name]
    adata.obs = adata.obs.merge(table, left_on=clustering, right_index=True, how="left")

    return cluster2celltype


#####################################################################
#                  Predict cell types using SCSA                    #
#####################################################################

@beartype
def _match_database(marker_db: str | Path,
                    input_genes: list[str]) -> str:
    """
    Find best matching column in the marker database for the input genes.

    Parameters
    ----------
    marker_db : str | Path
        Path to marker database.
    input_genes : list[str]
        List of input genes.

    Returns
    -------
    str
        Name of best matching column in database
    """

    user_database = pd.read_csv(marker_db, sep="\t")

    highest_perc = -1
    for column in user_database.columns:
        database_genes = set(user_database[column].tolist())
        genes_overlap = set(input_genes).intersection(database_genes)

        percent_overlap = len(genes_overlap) / len(input_genes) * 100

        if percent_overlap > highest_perc:
            highest_perc = percent_overlap
            n_overlap = len(genes_overlap)
            highest_perc = percent_overlap
            best_column = column

    if highest_perc == 0:
        logger.info("No match found in the marker database")
        sys.exit()

    logger.info(f"Best match between input genes and database were found in column '{best_column}' with {n_overlap} genes ({highest_perc:.1f}%)")

    return best_column


@beartype
def _get_rank_genes(d: dict[str, Any]) -> list[str]:
    """
    Get a list of unique rank genes from the nested adata.uns["rank_genes_groups"] dictionary.

    Parameters
    ----------
    d : dict[str, Any]
        The dictionary in adata.uns["rank_genes_groups"]

    Returns
    -------
    list[str]
        A list of unique gene names from  adata.uns["rank_genes_groups"]['names']
    """

    names_dict = {}  # collect names in a dict to remove duplicates
    for lst in d["names"]:
        for name in lst:
            names_dict[name] = ""

    genes = list(names_dict.keys())
    return genes


@beartype
def _fetch_ranked_genes(adata: sc.AnnData,
                        key: str,
                        gene_column: Optional[str] = None) -> dict[str, Any]:
    """
    Get a copy of the ranked genes in adata.uns, with the gene names optionally translated.

    Parameters
    ----------
    adata : sc.AnnData
        Adata object containing ranked genes in adata.uns.
    key : str
        The key in adata.uns where ranked genes are stored.
    gene_column : Optional[str], default None
        Name of the column in adata.var the gene names are translated to.
        If None, the gene names are kept as they are.

    Returns
    -------
    dict[str, Any]
        A copy of the dictionary in adata.uns[key].

    Raises
    ------
    KeyError
        If gene_column is not in adata.var
    """

    result = copy.deepcopy(adata.uns[key])
    if gene_column is not None:

        # gene_column must be in adata.var
        if gene_column not in adata.var.columns:
            raise KeyError(f'{gene_column} was not found in adata.var')

        # Translate index names to names from gene_column
        idx2name = dict(zip(adata.var.index, adata.var[gene_column]))
        for i in range(len(result["names"])):
            for j in range(len(result["names"][i])):
                result["names"][i][j] = idx2name[result["names"][i][j]]

    return result


@beartype
def _build_scsa_input(result: dict[str, Any]) -> pd.DataFrame:
    """
    Build the SCSA input table from an adata.uns["rank_genes_groups"] dictionary.

    Parameters
    ----------
    result : dict[str, Any]
        The dictionary in adata.uns["rank_genes_groups"]

    Returns
    -------
    pd.DataFrame
        Table of names, logfoldchanges, scores and pvals per group, with uppercase
        gene names and duplicated genes replaced by "_NA".
    """

    groups = result['names'].dtype.names
    dat = pd.DataFrame({group + '_' + key[:1]: result[key][group] for group in groups for key in ['names', 'logfoldchanges', 'scores', 'pvals']})
    # set gene name columns to uppercase
    for col in dat.columns:
        if col.endswith('_n'):
            dat[col] = dat[col].str.upper()

    # Fill duplicate genes with _NA
    name_columns = [col for col in dat if col.endswith("_n")]
    for col in name_columns:
        dups = dat[col].duplicated(keep='first')
        dat[col] = dat[col].mask(dups, other="_NA")  # replace all duplicates with _NA

    return dat


@beartype
def _run_scsa_command(python_path: str,
                      scsa_path: str | Path,
                      csv: str | Path,
                      results_path: str | Path,
                      fc: float | int,
                      pvalue: float,
                      marker_db: str | Path,
                      celltype_column: str,
                      db_gene_column: str) -> tuple[str, str, str]:
    """
    Run the SCSA script on a prepared input table.

    Parameters
    ----------
    python_path : str
        Path to the python executable used to run SCSA.
    scsa_path : str | Path
        Path to the SCSA script.
    csv : str | Path
        Path to the SCSA input table.
    results_path : str | Path
        Path the SCSA results are written to.
    fc : float | int
        SCSA parameter: Fold change threshold to filter genes.
    pvalue : float
        SCSA parameter: P-value threshold to filter genes.
    marker_db : str | Path
        Path to the marker database.
    celltype_column : str
        Name of the column in the marker database that contains the cell type annotation.
    db_gene_column : str
        Name of the column in the marker database that contains the gene names.

    Returns
    -------
    tuple[str, str, str]
        The decoded stdout, the decoded stderr and the executed command.

    Raises
    ------
    ValueError
        If the SCSA run fails.
    """

    scsa_cmd = [python_path, str(scsa_path),
                '-i', str(csv),
                '-f', str(fc),
                '-p', str(pvalue),
                '-o', str(results_path),
                '-m', 'txt',
                '--db', str(marker_db),
                '--cellcol', celltype_column,
                '--genecol', db_gene_column]

    logger.info('Running SCSA...')
    p = subprocess.run(scsa_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr = p.stderr.decode('utf-8')
    stdout = p.stdout.decode('utf-8')

    logger.debug(stdout)

    if p.returncode != 0:
        logger.error(stdout)
        raise ValueError(f"SCSA failed with error: {stderr}")

    return stdout, stderr, " ".join(scsa_cmd)


@beartype
def _parse_scsa_results(results_path: str | Path) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Read the SCSA results table and get the best scoring celltype per cluster.

    Parameters
    ----------
    results_path : str | Path
        Path to the SCSA results table.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, str]]
        The full SCSA results table and a cluster-to-celltype mapping
        (key: cluster name, value: cell type).
    """

    df = pd.read_csv(results_path, sep='\t', engine='python')

    # SCSA writes each cluster block sorted by descending Z-score, so the top row is the best scoring one
    df_max = df.groupby('Cluster', sort=False).head(1)
    df_max = df_max.drop(columns=['Z-score'])
    df_max = df_max.rename(columns={'Cell Type': 'Cell_Type'})
    df_max = df_max.astype(str)
    dictMax = dict(zip(df_max.Cluster, df_max.Cell_Type))

    for _, row in df.drop_duplicates(subset='Cluster', keep='first').iterrows():
        logger.info(f"Cluster {row['Cluster']} was annotated with celltype: {row['Cell Type']}")

    return df, dictMax


@deco.log_anndata
@beartype
def run_scsa(adata: sc.AnnData,
             gene_column: Optional[str] = None,
             gene_symbol: Literal['auto', 'symbol', 'id'] = 'auto',
             key: str = 'rank_genes_groups',
             column_added: str = 'SCSA_pred_celltype',
             inplace: bool = True,
             python_path: Optional[str] = None,
             species: Optional[Literal['Human', 'Mouse']] = 'Human',
             fc: float | int = 1.5,
             pvalue: float = 0.05,
             tissue: str = 'All',
             user_db: Optional[str] = None,
             celltype_column: str = "cell_name"
             ) -> Optional[sc.AnnData]:
    """
    Run SCSA cell type annotation and assign cell types to cluster in an adata object.

    This is a wrapper function that extracts ranked genes generated by scanpy.tl.rank_genes_groups
    function and generates input matrix for SCSA, then runs SCSA and assigns cell types to clusters
    in adata.obs.

    Also adds adata.uns['sctoolbox']['SCSA'] as a dictionary with the following keys:
    - 'results': SCSA result table
    - 'stderr': SCSA stderr
    - 'stdout': SCSA stdout
    - 'cmd': SCSA command

    Parameters
    ----------
    adata : sc.AnnData
        Adata object to be annotated, must contain ranked genes in adata.uns
    gene_column : str, default None
        Name of the column in adata.var that contains the gene names.
    gene_symbol : str, default 'auto'
        TODO Implement
        The type of gene symbol. One of "auto", "symbol" (gene name) or "id" (ensembl id).
    key : str, default 'rank_genes_groups'
        The key in adata.uns where ranked genes are stored.
    column_added : str, default 'SCSA_pred_celltype'
        The column name in adata.obs where the cell types will be added.
    inplace : bool, default True
        If True, cell types will be added to adata.obs.
    python_path : str, default None
        SCSA parameter: Path to python. If not given, will be inferred from sys.executable.
    species : Optional[Literal['Human', 'Mouse']], default 'Human'
        SCSA parameter: Supports only Human or Mouse. Set to None to use the user defined database given in user_db.
    fc : float, default 1.5
        SCSA parameter: Fold change threshold to filter genes.
    pvalue : float, default 0.05
        SCSA parameter: P-value threshold to filter genes.
    tissue : str, default 'All'
        TODO Implement
        SCSA parameter: A specific tissue can be defined.
    user_db : str, default None
        SCSA parameter: Path to the user defined marker database.
        Must contain at least two columns, one named "cell_name" (or set via celltype_column) for the cell type annotation,
        and at least one more column with gene names or ids (selected automatically from best gene overlap).
        Gene names/ ids have to be upper case!
    celltype_column : str, default 'cell_name'
        SCSA parameter: The column name in the user_db that contains the cell type annotation.

    Returns
    -------
    Optional[sc.AnnData]
        If inplace==False, returns adata with cell types in adata.obs
        Else return None

    Raises
    ------
    KeyError
        1. If key is not in adata.uns.
        2. If 'params' is not in adata.uns[key] or if 'groupby' is not in adata.uns[key]['params'].
        3. If gene column is not in adata.var
    ValueError
        1. If species parameter is not Human, Mouse or None.
        2. If no species and no user database is provided.
        3. If SCSA run fails

    Notes
    -----
    SCSA is run as a subprocess of the bundled 'sctoolbox/data/SCSA_custom.py' script.
    Its input table and raw output are written to a temporary directory unique to the call,
    which is removed again once the results are read.
    """

    if species is not None:
        species = species.capitalize()

    # ---- checking if columns exist in adata ---- #
    if not utils.adata.in_uns(adata, [key]):
        raise KeyError(f'{key} was not found in adata.uns! Run rank_genes_groups first')

    # Get groupby from adata.uns
    try:
        groupby = utils.adata.get_uns(adata, [key, 'params', 'groupby'])
    except ValueError as e:
        raise KeyError(f"Could not find 'params' within adata.uns[{key}]. Please ensure that this key contains results of rank_genes_groups.") from e

    # Check user.db
    if not user_db and not species:
        raise ValueError('If no species is provided, user_db must be given! Supported species are: human or mouse! If you want to annotate other species, please provide a marker genes list using the parameter: user_db')

    # Get paths to scripts and files
    if not python_path:
        python_path = sys.executable

    scsa_path = importlib_resources.files("sctoolbox") / "data" / "SCSA_custom.py"

    if species is not None:
        marker_db = importlib_resources.files("sctoolbox") / "data" / "celltype_markers" / f"cellmarker_{species.lower()}.tsv"
    else:
        marker_db = user_db

    # ---- fetching ranked genes from adata.uns ---- #
    result = _fetch_ranked_genes(adata, key, gene_column)

    # ---- Find out which gene symbol to use ---- #
    all_genes = [g.upper() for g in _get_rank_genes(result)]
    logger.info("Found {} genes from input ranked genes".format(len(all_genes)))
    logger.info("Checking if genes are in the database...")

    # Read database and find best matching gene column
    db_gene_column = _match_database(marker_db, all_genes)

    # ---- Setup table for SCSA input ---- #
    dat = _build_scsa_input(result)

    # Save input and results within a temporary directory unique to this call
    temp_dir = tempfile.mkdtemp()
    try:
        # Save to file
        csv = Path(temp_dir) / 'scsa_input.csv'
        dat.to_csv(csv)

        # ---- run SCSA command ---- #
        results_path = Path(temp_dir) / 'scsa_results.txt'
        stdout, stderr, cmd = _run_scsa_command(python_path, scsa_path, csv, results_path, fc, pvalue,
                                                marker_db, celltype_column, db_gene_column)

        # ---- read results_path and assign to adata.obs ---- #
        # Save the celltype with the best z-score to adata.obs
        df, dictMax = _parse_scsa_results(results_path)

        logger.info(f"Done. Best scoring celltype was added to '{column_added}' and the full results were added to adata.uns['sctoolbox']['SCSA']")

        # Save results to uns dictionary
        scsa_uns_dict = {"results": df,
                         "stderr": stderr,
                         "stdout": stdout,
                         "cmd": cmd}
    finally:
        # Remove the temporary files and the directory itself
        utils.io.rm_tmp(temp_dir=temp_dir, all=True, rm_dir=True)

    # Add the annotated celltypes to the anndata-object
    if inplace:
        adata.obs[column_added] = adata.obs[groupby].map(dictMax)
        utils.adata.add_uns_info(adata, "SCSA", scsa_uns_dict)
    else:
        assigned_adata = adata.copy()
        assigned_adata.obs[column_added] = assigned_adata.obs[groupby].map(dictMax)
        utils.adata.add_uns_info(assigned_adata, "SCSA", scsa_uns_dict)
        return assigned_adata


#####################################################################
#                    Reference-based annotation                     #
#####################################################################

@beartype
def _celltypist_input(adata: sc.AnnData,
                      layer: Optional[str] = None) -> sc.AnnData:
    """
    Build the log1p normalized (10,000 counts per cell) input object for CellTypist.

    Parameters
    ----------
    adata : sc.AnnData
        Adata object containing raw counts or log1p normalized (10,000 counts per cell) values.
    layer : Optional[str], default None
        Name of the layer to use. If None, adata.X is used.

    Returns
    -------
    sc.AnnData
        A new adata object with only the log1p normalized matrix, the var_names and the obs_names.
        The input adata is not modified.

    Raises
    ------
    KeyError
        If layer is not in adata.layers.
    ValueError
        If the matrix is neither integer counts nor log1p normalized to 10,000 counts per cell.
    """

    if layer is not None and layer not in adata.layers:
        raise KeyError(f"Layer '{layer}' was not found in adata.layers.")
    matrix = adata.X if layer is None else adata.layers[layer]

    # check the format on a subset of cells
    subset = matrix[:1000]
    if issparse(subset):
        is_counts = utils.checker.is_integer_array(subset.data)
    else:
        subset = np.asarray(subset)
        is_counts = utils.checker.is_integer_array(subset)

    celltypist_adata = sc.AnnData(X=matrix.astype(np.float32),  # astype copies, so adata stays untouched
                                  obs=pd.DataFrame(index=adata.obs_names),
                                  var=pd.DataFrame(index=adata.var_names))

    if is_counts:
        logger.info("Found raw counts. Normalizing to 10,000 counts per cell and log1p transforming for CellTypist.")
        sc.pp.normalize_total(celltypist_adata, target_sum=1e4)
        sc.pp.log1p(celltypist_adata)
        return celltypist_adata

    # expm1 only after the counts check: it overflows on counts
    row_sums = np.asarray(subset.expm1().sum(axis=1)).ravel() if issparse(subset) else np.expm1(subset).sum(axis=1)
    if not np.allclose(row_sums, 1e4, rtol=1e-3):
        raise ValueError("CellTypist input must be either raw integer counts or log1p normalized to 10,000 counts per cell. "
                         "Please select a matching layer with the 'layer' parameter.")

    return celltypist_adata


@deco.log_anndata
@beartype
def run_celltypist(adata: sc.AnnData,
                   model: str = "Immune_All_Low.pkl",
                   layer: Optional[str] = None,
                   majority_voting: Optional[str] = None,
                   model_dir: Optional[str] = None,
                   prefix: str = "celltypist_") -> None:
    """
    Annotate cell types with a pretrained CellTypist model.

    The predictions are added to adata.obs in place:
    - '<prefix>predicted_labels': the predicted cell type per cell
    - '<prefix>conf_score': the highest probability per cell
    - '<prefix>majority_voting': the majority voting cell type per cluster (only if majority_voting is set)

    Parameters
    ----------
    adata : sc.AnnData
        Adata object to be annotated. The chosen matrix must contain either raw integer counts,
        which are normalized internally, or values log1p normalized to 10,000 counts per cell.
        Any other format raises a ValueError. The matrix itself is not modified.
    model : str, default "Immune_All_Low.pkl"
        Path to a CellTypist model file or the name of a CellTypist model.
        A path (containing a directory part) must exist and is never downloaded.
        A model name is looked up in the model directory and downloaded there if it is missing.
        See celltypist.models.models_description() for the available models.
    layer : Optional[str], default None
        Name of the layer to use. If None, adata.X is used.
    majority_voting : Optional[str], default None
        Name of an adata.obs clustering column used for majority voting. If None, no majority voting is done.
    model_dir : Optional[str], default None
        Directory where models are stored and downloaded to.
        If None, sctoolbox.settings.model_dir is used, or CellTypist's own default location if that is empty.
    prefix : str, default ``"celltypist_"``
        Prefix of the columns added to adata.obs.

    Raises
    ------
    KeyError
        1. If layer is not in adata.layers.
        2. If majority_voting is not a column in adata.obs.
    FileNotFoundError
        1. If model is a path to a file that does not exist.
        2. If the model could not be downloaded.
    """

    utils.checker.check_module("celltypist")
    from celltypist import models
    import celltypist

    if majority_voting is not None and majority_voting not in adata.obs.columns:
        raise KeyError(f"Column '{majority_voting}' was not found in adata.obs.")

    celltypist_adata = _celltypist_input(adata, layer)

    # ---- find or download the model ---- #
    model_path = Path(model)
    if not model_path.is_file():
        if model_path.name != model:  # a path, not a model name
            raise FileNotFoundError(f"CellTypist model file '{model}' was not found.")
        model_dir = Path(model_dir or settings.model_dir or models.models_path)
        model_path = model_dir / model
        if not model_path.is_file():
            model_dir.mkdir(parents=True, exist_ok=True)

            # CellTypist downloads to the module global models_path and has no path parameter
            default_models_path = models.models_path
            models.models_path = str(model_dir)
            try:
                models.download_models(model=model)
            finally:
                models.models_path = default_models_path

            # download_models logs errors instead of raising
            if not model_path.is_file():
                raise FileNotFoundError(f"CellTypist model '{model}' could not be downloaded to '{model_dir}'.")

    loaded_model = models.Model.load(str(model_path.resolve()))

    # ---- run CellTypist ---- #
    if majority_voting is not None:
        predictions = celltypist.annotate(celltypist_adata, model=loaded_model, majority_voting=True,
                                          over_clustering=adata.obs[majority_voting])
    else:
        predictions = celltypist.annotate(celltypist_adata, model=loaded_model)

    columns = {f"{prefix}predicted_labels": predictions.predicted_labels["predicted_labels"].values,
               f"{prefix}conf_score": predictions.probability_matrix.max(axis=1).values}
    if majority_voting is not None:
        columns[f"{prefix}majority_voting"] = predictions.predicted_labels["majority_voting"].values

    for column, values in columns.items():
        adata.obs[column] = values

    logger.info(f"Added CellTypist predictions to adata.obs columns: {list(columns)}")


@beartype
def _scanvi_map_query(adata: sc.AnnData,
                      query: sc.AnnData,
                      reference_model: Any,
                      query_epochs: Optional[int],
                      column_added: str) -> None:
    """
    Adapt a trained scANVI model to the query and add its predictions to adata.obs.

    Parameters
    ----------
    adata : sc.AnnData
        Adata object the predictions are added to in place.
    query : sc.AnnData
        Minimal query object with the model genes, batch and unlabeled label column. It is modified in place.
    reference_model : Any
        Trained scvi.model.SCANVI model.
    query_epochs : Optional[int]
        Number of epochs to adapt the model to the query. If None, scvi-tools chooses the number.
    column_added : str
        Name of the adata.obs column the predictions are added to.
    """

    import scvi

    # ---- adapt the model to the query ---- #
    scvi.model.SCANVI.prepare_query_anndata(query, reference_model)
    qmodel = scvi.model.SCANVI.load_query_data(query, reference_model)
    qmodel.train(max_epochs=query_epochs, plan_kwargs={"weight_decay": 0.0})

    # ---- predict ---- #
    adata.obs[column_added] = pd.Categorical(qmodel.predict())
    adata.obs[f"{column_added}_probability"] = qmodel.predict(soft=True).max(axis=1).values

    logger.info(f"Added scANVI predictions to adata.obs columns: ['{column_added}', '{column_added}_probability']")


@beartype
def _model_gene_names(model_var: pd.DataFrame, gene_column: Optional[str]) -> pd.Series:
    """
    Map the gene names of a model .var column to the model genes.

    Parameters
    ----------
    model_var : pd.DataFrame
        The .var table of the model.
    gene_column : Optional[str]
        Name of the model_var column with the gene names. If None, the model var_names are used.

    Returns
    -------
    pd.Series
        The model var_names, indexed by the gene names. Names occurring more than once are ambiguous and left out.
    """

    if gene_column is None:
        return pd.Series(model_var.index, index=model_var.index)
    ambiguous = model_var[gene_column].duplicated(keep=False)
    return pd.Series(model_var.index[~ambiguous], index=model_var[gene_column][~ambiguous].values)


@deco.log_anndata
@beartype
def run_scanvi(adata: sc.AnnData,  # noqa: C901
               reference: sc.AnnData | str,
               label_column: str,
               layer: Optional[str] = None,
               reference_layer: Optional[str] = None,
               batch_column: Optional[str] = None,
               column_added: str = "scANVI_pred_celltype",
               scvi_epochs: Optional[int] = None,
               scanvi_epochs: Optional[int] = None,
               query_epochs: Optional[int] = None,
               random_state: Optional[int] = 0) -> None:
    """
    Transfer cell type labels from an annotated reference with scANVI.

    Training follows the scArches approach: a scVI model and then a scANVI model are trained
    on the reference only. The scANVI model is then adapted to the query and predicts its cell types.
    Labels therefore come from the reference only.

    The predictions are added to adata.obs in place:
    - '<column_added>': the predicted cell type per cell
    - '<column_added>_probability': the highest probability per cell

    Apart from these columns, adata and reference are not modified.

    Parameters
    ----------
    adata : sc.AnnData
        Adata object to be annotated (the query). The chosen matrix must contain raw counts.
    reference : sc.AnnData | str
        Annotated reference adata object or path to an .h5ad file. The chosen matrix must contain raw counts.
        Only genes shared with adata are used, so a reference subset to highly variable genes speeds up training.
    label_column : str
        Name of the reference.obs column with the cell type labels.
        Reference cells with NaN labels are used as unlabeled cells ("Unknown" for scANVI).
    layer : Optional[str], default None
        Name of the adata layer with the counts. If None, adata.X is used.
    reference_layer : Optional[str], default None
        Name of the reference layer with the counts. If None, reference.X is used.
    batch_column : Optional[str], default None
        Name of a batch column present in adata.obs and reference.obs.
        If None, the dataset of origin (reference or query) is used as batch.
    column_added : str, default "scANVI_pred_celltype"
        Name of the adata.obs column the predictions are added to.
    scvi_epochs : Optional[int], default None
        Number of epochs to train the scVI model on the reference. If None, scvi-tools chooses the number.
    scanvi_epochs : Optional[int], default None
        Number of epochs to train the scANVI model on the reference. If None, scvi-tools chooses the number.
    query_epochs : Optional[int], default None
        Number of epochs to adapt the scANVI model to the query. If None, scvi-tools chooses the number.
    random_state : Optional[int], default 0
        Random seed for reproducible results. It is set via scvi.settings.seed, which reseeds Python,
        numpy and torch globally, so it also affects code run afterwards. If None, no seed is set.

    Raises
    ------
    KeyError
        1. If label_column is not in reference.obs.
        2. If layer is not in adata.layers or reference_layer is not in reference.layers.
        3. If batch_column is not in both adata.obs and reference.obs.
    ValueError
        1. If all reference labels are NaN.
        2. If the reference labels contain "Unknown", which marks unlabeled cells for scANVI.
        3. If adata or reference has non-unique var_names.
        4. If adata and reference share no genes.
    """

    utils.checker.check_module("scvi", "scvi-tools can be installed with e.g. 'pip install scvi-tools'.")
    import scvi

    if isinstance(reference, str):
        reference = sc.read_h5ad(reference)

    # ---- check input ---- #
    if label_column not in reference.obs.columns:
        raise KeyError(f"Column '{label_column}' was not found in reference.obs.")
    n_unlabeled = reference.obs[label_column].isna().sum()
    if n_unlabeled == reference.n_obs:
        raise ValueError(f"All reference labels in '{label_column}' are NaN.")
    if (reference.obs[label_column] == "Unknown").any():
        raise ValueError(f"The reference label 'Unknown' in '{label_column}' is reserved for unlabeled cells. Please rename it.")
    if n_unlabeled > 0:
        logger.info(f"{n_unlabeled} reference cells with NaN in '{label_column}' are used as unlabeled cells.")
    for obj, obj_layer, name in [(adata, layer, "adata"), (reference, reference_layer, "reference")]:
        if obj_layer is not None and obj_layer not in obj.layers:
            raise KeyError(f"Layer '{obj_layer}' was not found in {name}.layers.")
        if not obj.var_names.is_unique:
            raise ValueError(f"{name}.var_names are not unique. Please run {name}.var_names_make_unique() first.")
    if batch_column is not None and not (batch_column in adata.obs.columns and batch_column in reference.obs.columns):
        raise KeyError(f"Column '{batch_column}' was not found in both adata.obs and reference.obs.")

    genes = reference.var_names.intersection(adata.var_names)
    if len(genes) == 0:
        raise ValueError("adata and reference share no genes.")
    logger.info(f"Using {len(genes)} genes shared by adata and reference.")

    if random_state is not None:
        scvi.settings.seed = random_state

    # ---- build minimal objects, so the input objects stay untouched ---- #
    batch_key = batch_column or "_batch"
    objects = {}
    for name, obj, obj_layer in [("reference", reference, reference_layer), ("query", adata, layer)]:
        matrix = obj.X if obj_layer is None else obj.layers[obj_layer]
        obs = pd.DataFrame({batch_key: obj.obs[batch_column].values if batch_column else name}, index=obj.obs_names)
        objects[name] = sc.AnnData(X=matrix[:, obj.var_names.get_indexer(genes)],  # fancy indexing copies
                                   obs=obs,
                                   var=pd.DataFrame(index=genes))
    ref, query = objects["reference"], objects["query"]
    # drop unused categories: a label without cells breaks load_query_data and must not be predicted
    labels = pd.Categorical(reference.obs[label_column].values).remove_unused_categories()
    if n_unlabeled > 0:
        labels = labels.add_categories("Unknown").fillna("Unknown")
    ref.obs[label_column] = labels
    query.obs[label_column] = "Unknown"

    # ---- train on the reference ---- #
    scvi.model.SCVI.setup_anndata(ref, batch_key=batch_key, labels_key=label_column)
    vae = scvi.model.SCVI(ref)
    vae.train(max_epochs=scvi_epochs)

    lvae = scvi.model.SCANVI.from_scvi_model(vae, unlabeled_category="Unknown")
    lvae.train(max_epochs=scanvi_epochs)

    _scanvi_map_query(adata, query, lvae, query_epochs, column_added)


@deco.log_anndata
@beartype
def run_scanvi_pretrained(adata: sc.AnnData,  # noqa: C901
                          model: str,
                          layer: Optional[str] = None,
                          batch_column: Optional[str] = None,
                          gene_column: Optional[str] = "auto",
                          column_added: str = "scANVI_pred_celltype",
                          query_epochs: Optional[int] = None,
                          model_dir: Optional[str] = None,
                          random_state: Optional[int] = 0) -> None:
    """
    Predict cell types by mapping the data onto a pretrained scANVI model.

    The query is mapped onto the pretrained model following the scArches approach,
    without training on a reference. Labels therefore come from the model only.

    The predictions are added to adata.obs in place:
    - '<column_added>': the predicted cell type per cell
    - '<column_added>_probability': the highest probability per cell

    Apart from these columns, adata is not modified.

    Parameters
    ----------
    adata : sc.AnnData
        Adata object to be annotated (the query). The chosen matrix must contain raw counts.
    model : str
        Name of a scvi-hub model, e.g. "scvi-tools/tabula-sapiens-heart-scanvi", or path to a local model folder
        saved with save_anndata=True. See https://huggingface.co/scvi-tools for the available models.
        A scvi-hub model needs huggingface_hub, e.g. via 'pip install scvi-tools[hub]'.
    layer : Optional[str], default None
        Name of the adata layer with the counts. If None, adata.X is used.
    batch_column : Optional[str], default None
        Name of an adata.obs column whose values are used as batches. Values not in the model become new batch
        categories of the model; values equal to a model batch are mapped onto that batch.
        If None, all cells form one batch "query".
    gene_column : Optional[str], default "auto"
        Name of a model .var column, e.g. "feature_name", whose values match adata.var_names.
        Values occurring more than once are ambiguous and not used.
        If None, adata.var_names are matched to the model var_names.
        If "auto", the model var_names or the text column of the model .var matching the most adata.var_names is
        used (the var_names on a tie), and the choice is logged. E.g. the CELLxGENE-based scvi-hub models have
        Ensembl IDs as var_names and gene symbols in "feature_name".
        Model genes missing in adata are set to zero; a warning is logged if more than 20 % are missing,
        as the predictions may then be less reliable.
    column_added : str, default "scANVI_pred_celltype"
        Name of the adata.obs column the predictions are added to.
    query_epochs : Optional[int], default None
        Number of epochs to adapt the scANVI model to the query. If None, scvi-tools chooses the number.
    model_dir : Optional[str], default None
        Directory where scvi-hub models are downloaded to.
        If None, sctoolbox.settings.model_dir is used, or the Hugging Face cache if that is empty.
    random_state : Optional[int], default 0
        Random seed for reproducible results. It is set via scvi.settings.seed, which reseeds Python,
        numpy and torch globally, so it also affects code run afterwards. If None, no seed is set.

    Raises
    ------
    KeyError
        1. If layer is not in adata.layers.
        2. If batch_column is not in adata.obs.
        3. If gene_column is not in the model .var.
    ValueError
        1. If adata has non-unique var_names.
        2. If the model cannot be loaded as a scANVI model, e.g. a scVI-only model.
        3. If batch_column is set, but the model has no batch key.
        4. If the model uses covariates (categorical_covariate_keys, continuous_covariate_keys or size_factor_key),
           which are not supported.
        5. If adata and the model share no genes.
    FileNotFoundError
        If model looks like a path (e.g. starts with '.', '/' or '~'), but the folder does not exist.
    """

    utils.checker.check_module("scvi", "scvi-tools can be installed with e.g. 'pip install scvi-tools'.")
    import scvi

    # ---- check input ---- #
    if layer is not None and layer not in adata.layers:
        raise KeyError(f"Layer '{layer}' was not found in adata.layers.")
    if not adata.var_names.is_unique:
        raise ValueError("adata.var_names are not unique. Please run adata.var_names_make_unique() first.")
    if batch_column is not None and batch_column not in adata.obs.columns:
        raise KeyError(f"Column '{batch_column}' was not found in adata.obs.")

    # ---- find or download the model ---- #
    folder = model
    if not Path(model).is_dir():
        if model.startswith((".", "~")) or Path(model).anchor or len(Path(model).parts) > 2:  # a path, not "org/name"
            raise FileNotFoundError(f"Model folder '{model}' was not found.")
        utils.checker.check_module("huggingface_hub", "It can be installed with e.g. 'pip install scvi-tools[hub]'.")
        from scvi.hub import HubModel  # not loaded by import scvi
        folder = HubModel.pull_from_huggingface_hub(model, cache_dir=model_dir or settings.model_dir or None).local_dir
        logger.info(f"Using scvi-hub model '{model}' from '{folder}'.")

        # shortcut: huggingface_hub's thread_map deletes tqdm._lock, so scvi's progress bar then fails in Jupyter
        # (AttributeError '_lock'); restoring the lock works around it, remove when fixed upstream
        from tqdm.auto import tqdm
        tqdm.get_lock()

    try:
        reference_model = scvi.model.SCANVI.load(folder)
    except ValueError as err:
        raise ValueError(f"'{model}' could not be loaded as a scANVI model (only scANVI models are supported, "
                         f"as they carry a cell type classifier; for scVI-only models see #463): {err}") from err

    setup_args = reference_model.adata_manager.registry["setup_args"]
    labels_key, batch_key, model_layer = setup_args["labels_key"], setup_args["batch_key"], setup_args["layer"]
    if batch_column is not None and batch_key is None:
        raise ValueError(f"Column '{batch_column}' cannot be used, as the model has no batch key.")
    covariates = {key: setup_args[key] for key in ("categorical_covariate_keys", "continuous_covariate_keys",
                                                   "size_factor_key") if setup_args.get(key)}
    if covariates:
        raise ValueError(f"'{model}' uses covariates, which are not supported: {covariates}")

    # ---- match genes; names maps the query gene names to the model genes ---- #
    model_var = reference_model.adata.var
    if gene_column == "auto":
        candidates = [None] + [c for c in model_var.columns if not pd.api.types.is_numeric_dtype(model_var[c])]
        gene_column = max(candidates, key=lambda c: adata.var_names.isin(_model_gene_names(model_var, c).index).sum())
        choice = "the model var_names" if gene_column is None else f"the model .var column '{gene_column}'"
        logger.info(f"Matching genes by {choice} (gene_column='auto').")
    elif gene_column is not None and gene_column not in model_var.columns:
        raise KeyError(f"Column '{gene_column}' was not found in the model .var.")
    names = _model_gene_names(model_var, gene_column)
    if len(names) < len(model_var):
        logger.info(f"Not using {len(model_var) - len(names)} model genes with ambiguous values in '{gene_column}'.")

    genes = adata.var_names[adata.var_names.isin(names.index)]
    if len(genes) == 0:
        raise ValueError("adata and the model share no genes.")
    logger.info(f"{len(genes)} of {len(model_var)} model genes found in adata.")
    missing = 1 - len(genes) / len(model_var)
    if missing > 0.2:
        logger.warning(f"{missing:.1%} of the model genes are missing in adata and set to zero. "
                       "The predictions may be less reliable.")

    # ---- build a minimal query, so adata stays untouched ---- #
    matrix = adata.X if layer is None else adata.layers[layer]
    obs = pd.DataFrame({labels_key: setup_args["unlabeled_category"]}, index=adata.obs_names)
    if batch_key is not None:
        obs[batch_key] = adata.obs[batch_column].values if batch_column else "query"
    query = sc.AnnData(X=matrix[:, adata.var_names.get_indexer(genes)],  # fancy indexing copies
                       obs=obs,
                       var=pd.DataFrame(index=names[genes].values))
    if model_layer is not None:
        query.layers[model_layer] = query.X

    if random_state is not None:
        scvi.settings.seed = random_state

    _scanvi_map_query(adata, query, reference_model, query_epochs, column_added)


#####################################################################
#                       Compare annotations                         #
#####################################################################

@beartype
def compare_annotations(adata: sc.AnnData, columns: list[str]) -> pd.DataFrame:
    """
    Compute the pairwise agreement of annotation columns as adjusted Rand index (ARI).

    The ARI is 1 for identical annotations (up to label renaming) and around 0 for random agreement.
    Each pair is compared on the cells where both columns are not NaN.
    A pair without such cells gets NaN and a warning. adata is not modified.

    Parameters
    ----------
    adata : sc.AnnData
        Annotated data matrix object.
    columns : list[str]
        Names of the adata.obs columns to compare.

    Returns
    -------
    pd.DataFrame
        Square matrix of pairwise ARI values with columns as index and columns.

    Raises
    ------
    KeyError
        If any of the columns is not found in adata.obs.
    ValueError
        If columns contains duplicate names.
    """

    from sklearn.metrics import adjusted_rand_score

    missing = [column for column in columns if column not in adata.obs.columns]
    if missing:
        raise KeyError(f"Columns {missing} were not found in adata.obs.")
    if len(set(columns)) < len(columns):
        raise ValueError(f"The columns to compare contain duplicate names: {columns}")

    ari = pd.DataFrame(1.0, index=columns, columns=columns)
    for i, column1 in enumerate(columns):
        for column2 in columns[i + 1:]:
            labels = adata.obs[[column1, column2]].dropna()
            if labels.empty:
                logger.warning(f"No cell is labeled in both '{column1}' and '{column2}'. Their ARI is set to NaN.")
                score = np.nan
            else:
                score = adjusted_rand_score(labels[column1], labels[column2])
            ari.loc[column1, column2] = ari.loc[column2, column1] = score

    return ari


#####################################################################
#                  Cell types using custom script                   #
#####################################################################
