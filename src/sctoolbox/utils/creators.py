"""Modules for creating files or directories."""

import re
from github import Github, Auth
from pathlib import Path
import tqdm
import requests

from beartype import beartype
from beartype.typing import Optional, Any, Literal

from sctoolbox._settings import settings
logger = settings.logger


@beartype
def add_analysis(dest: str,
                 analysis_name: str,
                 method: Literal["rna", "atac"] = "rna",
                 general: bool = True,
                 notes: Optional[str] = "notes.md",
                 **kwargs: Any) -> None:
    """
    Create and add a new analysis/run.

    This function will create a directory in `dest` with the name `analysis_name` and populate it with the selected analysis notebooks.

    Parameters
    ----------
    dest : str
        Path to which `analysis_name` directory is added.
    analysis_name : str
        Name of the new analysis run.
    method : Literal["rna", "atac"], default "rna"
        Type of notebooks to download.
    general : bool, default True
        Whether to download the notebooks independent of the method.
    notes : Optional[str], default "notes.md"
        Adds an empty notes file to the analysis folder.
    **kwargs : Any
        Forwarded to `github_download`.

    Raises
    ------
    FileNotFoundError
        If the directory given in `dest` does not exist.
    FileExistsError
        If the `analysis_name` already exists.
    """

    analysis_path = Path(dest)
    if not analysis_path.exists():
        raise FileNotFoundError("Analysis directory (dest) not found."
                                + "Please check if you entered the right "
                                + "directory or if it was setup correctly.")

    run_path = analysis_path / analysis_name

    if run_path.exists():
        raise FileExistsError(f"The analysis directory {run_path} already exists suggesting a preexisting analysis. "
                              + "Please use another name or manually delete the directory before trying again.")

    # create the directory
    run_path.mkdir()

    # Download notebooks
    logger.info(f"Downloading {method} notebooks...")

    # create a dict of default parameters
    ghd_params = {
        "outpath": str(run_path),
        "match": ".ipynb|.yaml|.pptx",
    }
    ghd_params.update(kwargs)

    # method specific notebooks
    if method == "rna":
        nb_path = "rna_analysis/notebooks"
    elif method == "atac":
        nb_path = "atac_analysis/notebooks"

    github_download(path=nb_path, **ghd_params)

    # general notebooks
    if general:
        logger.info("Downloading general notebooks...")
        # update the parameters to download the general notebooks to the notebooks dir
        ghd_params.update({
            "outpath": str(Path(run_path) / nb_path),
            "keep_repo_structure": False
        })

        github_download(path="general_notebooks", **ghd_params)

    # add an empty notes file
    if notes:
        (run_path / notes).touch()


@beartype
def github_download(path: str,
                    repo: str = "loosolab/SC-Framework",
                    outpath: str = ".",
                    keep_repo_structure: bool = True,
                    match: Optional[str] = None,
                    access_token: Optional[str] = None,
                    overwrite: bool = False,
                    reference: Optional[str] = None) -> None:
    """
    Download the a file or directory from the given repository.

    Parameters
    ----------
    path : str
        Path to a file or folder within the repository. This is not a recursive downloader, meaning that directories in the specified path will be ignored.
    repo : str, default loosolab/SC-Framework
        The repository name.
    outpath : str, default .
        Local path where the file(s) will be saved.
    keep_repo_structure : bool, default True
        If True, will create the path given by `path` in the location given by `outpath`.
    match : Optional[str], default None
        Regex; matching files will be downloaded.
    access_token : Optional[str], default None
        GitHub personal access token. May be supplied in case of throttling.
        See `here <https://github.com/settings/tokens>`_ to create one (you have to be logged in).
    overwrite : bool, default False
        Skip or overwrite preexisting files.
    reference : Optional[str], default None
        Download the files from a specific branch/tag/commit. Can be a branch name, tag name or a commit-sha.
    """
    # authenticate
    if access_token:
        auth = Auth.Token(access_token)
    else:
        auth = None

    # initialize GitHub
    with Github(auth=auth) as github:
        # connect to repository
        repo_ = github.get_repo(repo)

        # get the contents of the path
        content = repo_.get_contents(**{"path": path, "ref": reference} if reference else {"path": path})

        if not isinstance(content, list):
            content = [content]

        # filter based on the match regex
        if match:
            content = [f for f in content if re.search(match, f.name)]

        # save files to the output folder
        for f in tqdm.tqdm(content, desc="Downloading"):
            # construct the path + filename
            out_path = Path(outpath) / (f.path if keep_repo_structure else f.name)

            # ignore directories
            if f.type == "file":
                logger.debug(f"Downloading {f.name}")

                # warn and skip instead of overwriting a file
                if not overwrite and out_path.exists():
                    logger.warning(f"{out_path} already exists. Skipping...")
                    continue

                # create the directories if necessary
                out_path.parent.mkdir(parents=True, exist_ok=True)

                # write the files
                try:
                    content_data = f.decoded_content

                    # Write based on content type/encoding
                    if isinstance(content_data, bytes):
                        out_path.write_bytes(content_data)
                    else:
                        # try to write as string if no encoding is given
                        out_path.write_text(str(content_data), encoding='utf-8')

                except Exception:
                    # If there's an issue, fall back to direct download
                    try:
                        response = requests.get(f.download_url)
                        out_path.write_bytes(response.content)
                    except Exception as e2:
                        logger.error(f"Failed to download {f.name}: {e2}")
