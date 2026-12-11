"""Modules for creating files or directories."""

import os
import re
import shutil
import tarfile
import tempfile
import uuid
from github import Github, Auth
from pathlib import Path, PurePosixPath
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
    # initialize GitHub
    with Github(auth=_github_auth(access_token)) as github:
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


@beartype
def github_download_repo(repo: str,
                         outpath: Optional[str] = None,
                         reference: Optional[str] = None,
                         access_token: Optional[str] = None,
                         overwrite: bool = False) -> str:
    """
    Download a complete GitHub repository including all subdirectories.

    The repository is downloaded as a tarball and extracted into `outpath`, without the top-level folder GitHub adds to the archive.
    This needs four requests (repository, commit, archive link and download) and no `git` installation.
    The requested reference and the commit SHA it resolves to are written to the log, so the downloaded version can be reproduced.

    Parameters
    ----------
    repo : str
        The repository name, e.g. "loosolab/denis".
    outpath : Optional[str], default None
        Local folder the repository is extracted to. If None, `sctoolbox.settings.repo_dir` is used.
        An existing non-empty folder is reused without downloading, unless `overwrite` is True.
    reference : Optional[str], default None
        Download a specific branch/tag/commit. Can be a branch name, tag name or a commit-sha. If None, the default branch is downloaded.
    access_token : Optional[str], default None
        GitHub personal access token. May be supplied in case of throttling.
        See `here <https://github.com/settings/tokens>`_ to create one (you have to be logged in).
    overwrite : bool, default False
        Replace the contents of an existing non-empty `outpath`. The old contents are only removed after the download succeeded.

    Returns
    -------
    str
        Absolute path to the downloaded repository.

    Raises
    ------
    ValueError
        If `outpath` is None and `sctoolbox.settings.repo_dir` is not set, if `outpath` exists but is not a folder,
        or if the archive contains a member that contains '..', would be written outside of `outpath` or is no regular file, directory or link.
    """
    if outpath is None:
        if not settings.repo_dir:
            raise ValueError("No output path given. Please set sctoolbox.settings.repo_dir or provide outpath.")
        outpath = settings.repo_dir
    outpath = os.path.abspath(outpath)

    if os.path.exists(outpath) and not os.path.isdir(outpath):
        raise ValueError(f"{outpath} exists but is not a folder.")

    # reuse an existing download
    if os.path.isdir(outpath) and os.listdir(outpath) and not overwrite:
        logger.warning(f"{outpath} already exists and is reused. It may not match the requested version. "
                       "Set overwrite=True to make sure the right version is downloaded.")
        return outpath

    with Github(auth=_github_auth(access_token)) as github:
        repo_ = github.get_repo(repo)
        sha = repo_.get_commit(reference or repo_.default_branch).sha
        url = repo_.get_archive_link("tarball", ref=sha)

    logger.info(f"Downloading {repo} at {reference or 'default branch'} (commit {sha}) to {outpath}")

    parent = os.path.dirname(outpath)
    Path(parent).mkdir(parents=True, exist_ok=True)

    # unique temporary names next to outpath, so concurrent runs can't collide and os.replace stays a rename
    with tempfile.NamedTemporaryFile(dir=parent, suffix=".tar.gz", delete=False) as archive:
        archive_path = archive.name
    tmp_dir = None

    try:
        # download the archive
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(archive_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)

        # os.mkdir applies the umask like a normal folder (mkdtemp would restrict it to the owner)
        tmp_dir = os.path.join(parent, f".{os.path.basename(outpath)}-{uuid.uuid4().hex}")
        os.mkdir(tmp_dir)

        with tarfile.open(archive_path) as tar:
            members = _strip_tar_members(tar, os.path.realpath(tmp_dir))

            # the members are validated above; the filter argument only exists in newer Python versions
            extract_kwargs = {"filter": "fully_trusted"} if hasattr(tarfile, "fully_trusted_filter") else {}
            tar.extractall(tmp_dir, members=members, **extract_kwargs)

        # replace the old repository only after the extraction succeeded
        if os.path.exists(outpath):
            shutil.rmtree(outpath)
        os.replace(tmp_dir, outpath)

    finally:
        if os.path.exists(archive_path):
            os.remove(archive_path)
        if tmp_dir and os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)

    return outpath


def _strip_tar_members(tar: tarfile.TarFile, root: str) -> list[tarfile.TarInfo]:
    """
    Strip the top-level folder from all archive members and validate them before anything is written.

    Parameters
    ----------
    tar : tarfile.TarFile
        The opened archive.
    root : str
        Absolute, resolved path of the folder the archive will be extracted to.

    Returns
    -------
    list[tarfile.TarInfo]
        The members without the top-level folder, renamed relative to `root`.

    Raises
    ------
    ValueError
        If a member name or hardlink target contains '..', if a member or its link target lies outside of `root`,
        or if a member is no regular file, directory or link.
    """
    # a path through a symlink can escape although it looks inside; git never stores files below a symlink
    symlinks = {PurePosixPath(m.name).parts[1:] for m in tar.getmembers() if m.issym()}

    members = []
    for member in tar.getmembers():
        parts = PurePosixPath(member.name).parts[1:]  # strip the top-level folder
        if not parts:
            continue

        # git never stores "..", so a member using it is crafted to hide a path through a symlink
        if ".." in parts or (member.islnk() and ".." in PurePosixPath(member.linkname).parts):
            raise ValueError(f"Archive member {member.name} contains '..' and is rejected.")

        if not _is_inside(parts, root, symlinks):
            raise ValueError(f"Archive member {member.name} would be written outside of the repository folder.")

        if member.issym():
            # symlink targets are relative to the folder containing the link
            if not _is_inside(parts[:-1] + PurePosixPath(member.linkname).parts, root, symlinks):
                raise ValueError(f"Archive member {member.name} links outside of the repository folder.")
        elif member.islnk():
            link_parts = PurePosixPath(member.linkname).parts[1:]
            if not link_parts or not _is_inside(link_parts, root, symlinks):
                raise ValueError(f"Archive member {member.name} links outside of the repository folder.")
            member.linkname = str(PurePosixPath(*link_parts))
        elif not (member.isfile() or member.isdir()):
            raise ValueError(f"Archive member {member.name} is no regular file, directory or link.")

        member.name = str(PurePosixPath(*parts))
        members.append(member)

    return members


def _is_inside(parts: tuple[str, ...], root: str, symlinks: set[tuple[str, ...]]) -> bool:
    """
    Check that a path relative to `root` does not leave it and does not pass through a symlink member.

    Parameters
    ----------
    parts : tuple[str, ...]
        Path components relative to `root`.
    root : str
        Absolute, resolved path of the folder the archive will be extracted to.
    symlinks : set[tuple[str, ...]]
        Path components (relative to `root`) of all symlink members of the archive.

    Returns
    -------
    bool
        True if the path is safe.
    """
    path = os.path.realpath(os.path.join(root, *parts))
    through_symlink = any(parts[:i] in symlinks for i in range(1, len(parts)))
    return os.path.commonpath([root, path]) == root and not through_symlink


def _github_auth(access_token: Optional[str]) -> Optional[Auth.Token]:
    """
    Create the GitHub authentication from an access token.

    Parameters
    ----------
    access_token : Optional[str]
        GitHub personal access token.

    Returns
    -------
    Optional[Auth.Token]
        The authentication or None if no token is given.
    """
    if access_token:
        return Auth.Token(access_token)

    return None
