"""Test settings class."""

import pytest
import os
import numpy as np
from io import StringIO
import sys

from sctoolbox.utils.adata import load_h5ad, get_adata_subsets
from sctoolbox import settings
from tests.conftest import DATA_DIR
logger = settings.logger


# --------------------------- FIXTURES ------------------------------ #


adata_path = os.path.join(DATA_DIR, "adata.h5ad")
config_path = os.path.join(DATA_DIR, "test_config.yaml")
config_path_nokey = os.path.join(DATA_DIR, "test_config_nokey.yaml")


@pytest.fixture(autouse=True)
def run_around_tests():
    """Fixture to reset settings after each test."""
    yield
    settings.reset()

# --------------------------- TESTS --------------------------------- #


@pytest.mark.parametrize("key, value",
                         [("figure_dir", "figures"),
                          ("figure_prefix", "test_"),
                          ("adata_input_dir", "data"),
                          ("threads", 4)])
def test_valid_settings(key, value):
    """Test that valid settings can be set."""
    setattr(settings, key, value)
    assert hasattr(settings, key)


def test_invalid_keys():
    """Assert if invalid settings raise ValueError or KeyError."""

    with pytest.raises(ValueError):
        settings.invalid_key = "value"

    for key in ["full_adata_input_prefix", "full_adata_output_prefix", "full_figure_prefix"]:
        with pytest.raises(ValueError):
            setattr(settings, key, "value")


@pytest.mark.parametrize("key, value",
                         [("figure_dir", 1),   # should be string
                          ("create_dirs", 1),  # should be bool
                          ("threads", "4")])
def test_invalid_values(key, value):
    """Assert that invalid values raise TypeError."""

    with pytest.raises(TypeError):
        setattr(settings, key, value)


def test_logfile_verbosity(tmp_path):
    """Check that info messages to stdout respect verbosity, and that all messages (including debug) are written to log file."""

    sys.stdout = mystdout = StringIO()  # for capturing stdout

    settings.verbosity = 1  # info
    settings.log_file = str(tmp_path / "test.log")

    # Read adata and run get_adata_subsets
    adata = load_h5ad(adata_path)
    adata.obs["condition"] = np.random.choice(["C1", "C2", "C3"], size=adata.shape[0])
    _ = get_adata_subsets(adata, "condition")

    # Check stdout
    sys.stdout = sys.__stdout__
    captured = mystdout.getvalue()
    assert "[INFO]" in captured       # check that info message from load_h5ad is in written log
    assert "[DEBUG]" not in captured  # check that debug message from get_adata_subsets is NOT in written log, since verbosity=1

    settings.close_logfile()

    # Read log file
    with open(settings.log_file, "r") as f:
        log = f.read()

        assert "[INFO]" in log   # check that info message from load_h5ad is in log file
        assert "[DEBUG]" in log  # check that debug message from get_adata_subsets is in log file


@pytest.mark.parametrize("key, path", [(None, config_path_nokey), ("01", config_path)])
def test_settings_from_config(key, path, tmp_path, monkeypatch):
    """Tests that the function is able to read the config yaml and and applies the settings."""
    monkeypatch.chdir(tmp_path)  # relative log_file from the config resolves into tmp_path
    settings.settings_from_config(path, key=key)
    assert getattr(settings, "overwrite_log")
    assert getattr(settings, "log_file") == "pipeline_output/logs/01_log.txt"


def test_invalid_key_settings_from_config():
    """Test that appropriate Error is returned if the given key is not found in the yaml."""
    with pytest.raises(KeyError, match="Key 01 not found in config file"):
        settings.settings_from_config(config_path_nokey, key="01")


def test_user_logging(tmp_path):
    """Test is logfile is correctly overwritten."""

    log_path = str(tmp_path / "test.log")

    settings.log_file = log_path
    logger.info("test_info")
    with open(settings.log_file) as f:
        assert "test_info" in f.read()

    # Set again to the same file
    settings.log_file = log_path
    logger.info("test_info2")
    with open(settings.log_file) as f:
        content = f.read()
    assert "test_info" in content  # check that the first log is still there
    assert "test_info2" in content

    # Set to overwrite the file
    settings.overwrite_log = True
    logger.info("test_info3")
    with open(settings.log_file) as f:
        content = f.read()
    assert "test_info2" not in content  # previous log was overwritten
    assert "test_info3" in content      # new log is there


def test_model_dir(tmp_path, monkeypatch):
    """Test that model_dir is created with a trailing slash, and that the default creates nothing."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "model_dir", "")
    assert settings.model_dir == ""
    assert list(tmp_path.iterdir()) == []  # default creates no directory

    model_dir = tmp_path / "models"
    monkeypatch.setattr(settings, "model_dir", str(model_dir))
    assert model_dir.is_dir()
    assert settings.model_dir.endswith("/")
