"""Test functions to download and create experiment folders."""

import io
import os
import tarfile
import logging
import sctoolbox.utils.creators as creator
from sctoolbox import settings
import pytest
from unittest.mock import MagicMock


# --------------------------- FIXTURES ------------------------------ #


TOP = "owner-repo-sha"
SHA = "0123456789abcdef"


def _make_tarball(members):
    """Build a gzipped tarball in memory.

    Parameters
    ----------
    members : list[tuple]
        Tuples of (name, content) for regular files, or (name, tarfile type, linkname) for links.

    Returns
    -------
    bytes
        The tarball content.
    """
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        top = tarfile.TarInfo(TOP)
        top.type = tarfile.DIRTYPE
        tar.addfile(top)

        for member in members:
            info = tarfile.TarInfo(member[0])
            if len(member) == 2:
                info.size = len(member[1])
                tar.addfile(info, io.BytesIO(member[1]))
            else:
                info.type = member[1]
                info.linkname = member[2]
                tar.addfile(info)

    return buffer.getvalue()


@pytest.fixture
def mock_download(mocker):
    """Mock the GitHub API and the tarball download.

    Returns
    -------
    Callable
        Takes the tarball members and returns the mocked repository and requests.get.
    """
    def _mock_download(members=None):
        if members is None:
            members = [(f"{TOP}/README.md", b"readme"), (f"{TOP}/sub/file.txt", b"content")]

        repo_ = MagicMock()
        repo_.default_branch = "main"
        repo_.get_commit.return_value.sha = SHA
        repo_.get_archive_link.return_value = "https://example.org/archive.tar.gz"

        github = MagicMock()
        github.__enter__.return_value = github
        github.get_repo.return_value = repo_
        mocker.patch("sctoolbox.utils.creators.Github", return_value=github)

        response = MagicMock()
        response.__enter__.return_value = response
        content = _make_tarball(members)
        response.iter_content.side_effect = lambda chunk_size=1: iter([content[:10], content[10:]])
        mock_get = mocker.patch("sctoolbox.utils.creators.requests.get", return_value=response)

        return repo_, mock_get

    return _mock_download


@pytest.fixture
def populated(tmp_path):
    """Create an existing checkout with one file.

    Returns
    -------
    pathlib.Path
        The checkout folder.
    """
    outpath = tmp_path / "dl" / "repo"
    outpath.mkdir(parents=True)
    (outpath / "old.txt").write_text("old")

    return outpath


# --------------------------- TESTS --------------------------------- #


def test_add_analysis_FNF(tmp_path):
    """Test the add_analysis FileNotFoundError."""
    path = tmp_path / "not_existing"

    assert not path.exists()

    with pytest.raises(FileNotFoundError):
        creator.add_analysis(dest=str(path), analysis_name="FNF")


def test_add_analysis_FE(tmp_path):
    """Test the add_analysis FileExistsError."""
    name = "existing_analysis"
    path = tmp_path / name

    path.mkdir()

    assert path.exists()

    with pytest.raises(FileExistsError):
        creator.add_analysis(dest=str(path.parent), analysis_name=name)


def test_add_analysis(mocker, tmp_path):
    """Test the add_analysis function."""
    mock_ghd = mocker.patch("sctoolbox.utils.creators.github_download")

    creator.add_analysis(dest=str(tmp_path), analysis_name="new_analysis")

    assert mock_ghd.call_count == 2


def test_github_download(tmp_path, mocker):
    """Test the github_download function."""
    # mock key functions used within github_download
    class mockGitHub:
        class mockRepo:
            class mockContent:
                def __init__(self, name, path, decoded_content) -> None:
                    self.name = name
                    self.path = path
                    self.decoded_content = decoded_content
                    self.type = "file"

            def get_contents(self, *args, **kwargs):
                return [
                    self.mockContent(name="fileA.txt", path="path/to/fileA.txt", decoded_content=b"caf\xc3\xa9"),  # codespell:ignore caf
                    self.mockContent(name="fileB.txt", path="fileB.txt", decoded_content="milk")
                ]

        def get_repo(self, *args, **kwargs):
            return self.mockRepo()

        # to enable context manager usage
        def __enter__(self):
            return self

        def __exit__(self, type, value, traceback):
            pass

    mocker.patch("sctoolbox.utils.creators.Github", return_value=mockGitHub())

    # the directory is empty
    assert not any(tmp_path.iterdir())

    creator.github_download(path=str(tmp_path), outpath=str(tmp_path))

    # the directory contains "downloaded" files
    assert any(tmp_path.iterdir())


def test_github_download_repo(tmp_path, mock_download):
    """Test that github_download_repo extracts the repository without the top-level folder."""
    mock_download(members=[
        (f"{TOP}/README.md", b"readme"),
        (f"{TOP}/sub/file.txt", b"content"),
        (f"{TOP}/sub/link.txt", tarfile.SYMTYPE, "../README.md"),
        (f"{TOP}/hard.txt", tarfile.LNKTYPE, f"{TOP}/sub/file.txt"),
    ])
    outpath = tmp_path / "dl" / "repo"

    result = creator.github_download_repo("owner/repo", outpath=str(outpath))

    assert result == str(outpath)
    assert os.path.isabs(result)
    assert (outpath / "README.md").read_bytes() == b"readme"
    assert (outpath / "sub" / "file.txt").read_bytes() == b"content"
    assert (outpath / "sub" / "link.txt").is_symlink()
    assert (outpath / "sub" / "link.txt").read_bytes() == b"readme"
    assert (outpath / "hard.txt").read_bytes() == b"content"
    assert not (outpath / TOP).exists()
    # no archive or temporary folder remains
    assert os.listdir(tmp_path / "dl") == ["repo"]
    # the folder has the default permissions of a normal folder, not the private ones of a temporary folder
    reference = tmp_path / "reference"
    reference.mkdir()
    assert outpath.stat().st_mode & 0o777 == reference.stat().st_mode & 0o777


@pytest.mark.parametrize("reference, expected", [("v1.0", "v1.0"), (None, "main")])
def test_github_download_repo_reference(tmp_path, mock_download, caplog, add_logger_handler, reference, expected):
    """Test that the reference is resolved to a SHA, which is used for the archive and logged."""
    repo_, _ = mock_download()

    with add_logger_handler(creator.logger, caplog.handler):
        with caplog.at_level(logging.INFO):
            creator.github_download_repo("owner/repo", outpath=str(tmp_path / "repo"), reference=reference)

    repo_.get_commit.assert_called_once_with(expected)
    repo_.get_archive_link.assert_called_once_with("tarball", ref=SHA)
    repo_.get_commits.assert_not_called()

    reference_text = reference if reference else "default branch"
    assert any("owner/repo" in m and reference_text in m and SHA in m for m in caplog.messages)


def test_github_download_repo_reuse(populated, mock_download, caplog, add_logger_handler):
    """Test that a non-empty outpath is reused without downloading."""
    _, mock_get = mock_download()

    with add_logger_handler(creator.logger, caplog.handler):
        with caplog.at_level(logging.WARNING):
            result = creator.github_download_repo("owner/repo", outpath=str(populated))

    assert result == str(populated)
    mock_get.assert_not_called()
    assert os.listdir(populated) == ["old.txt"]
    assert any("reused" in m and "overwrite=True" in m for m in caplog.messages)


def test_github_download_repo_outpath_file(tmp_path, mock_download):
    """Test that a file at outpath raises before downloading."""
    repo_, mock_get = mock_download()
    outpath = tmp_path / "repo"
    outpath.write_text("not a folder")

    with pytest.raises(ValueError):
        creator.github_download_repo("owner/repo", outpath=str(outpath))

    repo_.get_archive_link.assert_not_called()
    mock_get.assert_not_called()


def test_github_download_repo_empty_outpath(tmp_path, mock_download):
    """Test that an existing empty outpath is downloaded into."""
    _, mock_get = mock_download()
    outpath = tmp_path / "repo"
    outpath.mkdir()

    creator.github_download_repo("owner/repo", outpath=str(outpath))

    mock_get.assert_called_once()
    assert (outpath / "README.md").exists()


def test_github_download_repo_overwrite(populated, mock_download):
    """Test that overwrite replaces the contents of an existing checkout."""
    _, mock_get = mock_download()

    creator.github_download_repo("owner/repo", outpath=str(populated), overwrite=True)

    mock_get.assert_called_once()
    assert (populated / "README.md").exists()
    assert not (populated / "old.txt").exists()
    assert os.listdir(populated.parent) == ["repo"]


@pytest.mark.parametrize("member", [
    (f"{TOP}/../../evil.txt", b"evil"),
    (f"{TOP}/link", tarfile.SYMTYPE, "/etc"),
    (f"{TOP}/hard", tarfile.LNKTYPE, f"{TOP}/../../outside.txt"),
    (f"{TOP}/fifo", tarfile.FIFOTYPE, ""),
    [(f"{TOP}/up", tarfile.SYMTYPE, "."), (f"{TOP}/up/evil.txt", b"evil")],
    [(f"{TOP}/here", tarfile.SYMTYPE, "."), (f"{TOP}/parent", tarfile.SYMTYPE, "here/..")],
    # ".." inside the folder hides a path through the symlink a/b/l2
    [(f"{TOP}/x", tarfile.DIRTYPE, ""), (f"{TOP}/a/b/l2", tarfile.SYMTYPE, "../.."),
     (f"{TOP}/x/../a/b/l2/../evil.txt", b"evil")],
])
def test_github_download_repo_unsafe(tmp_path, populated, mock_download, member):
    """Test that unsafe tarball members are rejected without changing an existing checkout."""
    members = member if isinstance(member, list) else [member]
    mock_download(members=[(f"{TOP}/README.md", b"readme")] + members)

    with pytest.raises(ValueError):
        creator.github_download_repo("owner/repo", outpath=str(populated), overwrite=True)

    assert os.listdir(populated) == ["old.txt"]
    assert os.listdir(populated.parent) == ["repo"]
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "dl" / "evil.txt").exists()


def test_github_download_repo_settings(tmp_path, mock_download, monkeypatch):
    """Test that outpath defaults to settings.repo_dir."""
    mock_download()
    repo_dir = tmp_path / "repos" / "x"
    monkeypatch.setattr(settings, "repo_dir", str(repo_dir))

    result = creator.github_download_repo("owner/repo")

    assert result == str(repo_dir)
    assert (repo_dir / "README.md").exists()
    assert os.listdir(tmp_path / "repos") == ["x"]


def test_github_download_repo_no_outpath(mock_download, monkeypatch):
    """Test that an unset settings.repo_dir raises without downloading."""
    repo_, mock_get = mock_download()
    monkeypatch.setattr(settings, "repo_dir", "")

    with pytest.raises(ValueError):
        creator.github_download_repo("owner/repo")

    repo_.get_archive_link.assert_not_called()
    mock_get.assert_not_called()


def test_github_download_repo_download_error(populated, mock_download):
    """Test that a failed download leaves an existing checkout unchanged."""
    _, mock_get = mock_download()
    mock_get.return_value.raise_for_status.side_effect = RuntimeError("404")

    with pytest.raises(RuntimeError):
        creator.github_download_repo("owner/repo", outpath=str(populated), overwrite=True)

    assert os.listdir(populated) == ["old.txt"]
    assert os.listdir(populated.parent) == ["repo"]
