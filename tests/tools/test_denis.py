"""Tests for usage of DENIS within the sc framework."""
import os
import logging
import pytest
import sctoolbox.tools.denis as denis
import yaml


# --------------------------- FIXTURES -------------------------------- #


@pytest.fixture
def tobias_config(tmp_path):
    """Write a synthetic TOBIAS output layout.

    Returns
    -------
    str
        Path to the TOBIAS config yaml.
    """

    out = tmp_path / "tobias_output"
    for path in ["footprinting/Bcell_footprints.bw",
                 "footprinting/Tcell_footprints.bw",
                 "peak_calling/all_merged.bed",
                 "motifs/all_motifs.txt"]:
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).touch()

    (tmp_path / "genome.fa").touch()
    (tmp_path / "genes.gtf").touch()

    config = {"data": {"Bcell": ["Bcell.bam"], "Tcell": ["Tcell.bam"]},
              "run_info": {"output": str(out),
                           "fasta": str(tmp_path / "genome.fa"),
                           "gtf": str(tmp_path / "genes.gtf")}}
    yml_path = tmp_path / "TOBIAS_config.yml"
    with open(yml_path, "w") as f:
        yaml.dump(config, f)

    return str(yml_path)


def load_yaml(path):
    """Load a yaml file.

    Returns
    -------
    dict
        Content of the yaml file.
    """
    with open(path) as f:
        return yaml.safe_load(f)


# ------------------------------ TESTS --------------------------------- #


def test_write_DENIS_config(tmp_path):
    """Test write_DENIS_config success."""

    yml_path = str(tmp_path / "config.yml")
    denis.write_DENIS_config(yml_path,
                             score_bigwig="Bcell_footprints.bw",
                             peak_bed="all_merged.bed",
                             genome_fasta="genome.fa",
                             output="denis_output")
    with open(yml_path) as f:
        yml = yaml.safe_load(f)

    assert list(yml) == ["run_params", "footprint", "motif", "evaluation", "annotation", "go_enrichment"]

    assert yml["footprint"]["score_bigwig"] == "Bcell_footprints.bw"
    assert yml["footprint"]["peak_bed"] == "all_merged.bed"
    assert yml["footprint"]["genome_fasta"] == "genome.fa"
    assert yml["run_params"]["output"] == "denis_output"

    # unset optionals are empty strings
    assert yml["footprint"]["motif_file"] == ""
    assert yml["annotation"]["gtf"] == ""
    assert yml["go_enrichment"]["email"] == ""

    # given optionals are written
    denis.write_DENIS_config(yml_path,
                             score_bigwig=["Tcell_footprints.bw", "Bcell_footprints.bw"],
                             peak_bed="all_merged.bed",
                             genome_fasta="genome.fa",
                             output="denis_output",
                             motif_file="all_motifs.txt",
                             gtf="genes.gtf",
                             email="user@example.com",
                             threads=2)
    with open(yml_path) as f:
        yml = yaml.safe_load(f)

    assert yml["footprint"]["score_bigwig"] == ["Tcell_footprints.bw", "Bcell_footprints.bw"]
    assert yml["footprint"]["motif_file"] == "all_motifs.txt"
    assert yml["annotation"]["gtf"] == "genes.gtf"
    assert yml["go_enrichment"]["email"] == "user@example.com"
    assert yml["motif"]["discovery"]["threads"] == 2
    assert yml["evaluation"]["rescan"]["cores"] == 2
    assert yml["annotation"]["threads"] == 2


def test_write_DENIS_config_overrides(tmp_path):
    """Test write_DENIS_config section overrides."""

    yml_path = str(tmp_path / "config.yml")
    denis.write_DENIS_config(yml_path,
                             score_bigwig="Bcell_footprints.bw",
                             peak_bed="all_merged.bed",
                             genome_fasta="genome.fa",
                             output="denis_output",
                             footprint={"min_size": 6},
                             motif={"discovery": {"retry": 3}})
    with open(yml_path) as f:
        yml = yaml.safe_load(f)

    # overrides are applied
    assert yml["footprint"]["min_size"] == 6
    assert yml["motif"]["discovery"]["retry"] == 3

    # other default keys are kept
    assert yml["footprint"]["max_size"] == 100
    assert yml["footprint"]["score_bigwig"] == "Bcell_footprints.bw"
    assert yml["motif"]["discovery"]["escape_method"] == "strongest"
    assert yml["motif"]["processing"]["dpi"] == 300


def test_write_DENIS_config_unknown_section(tmp_path):
    """Test write_DENIS_config fails on an unknown override section."""

    yml_path = tmp_path / "config.yml"
    with pytest.raises(ValueError):
        denis.write_DENIS_config(str(yml_path),
                                 score_bigwig="Bcell_footprints.bw",
                                 peak_bed="all_merged.bed",
                                 genome_fasta="genome.fa",
                                 output="denis_output",
                                 unknown={"key": 1})

    assert not yml_path.exists()


def test_prepare_denis(tobias_config, tmp_path):
    """Test prepare_denis writes one config per group and comparison."""

    output = str(tmp_path / "denis")
    configs = denis.prepare_denis(tobias_config, output, comparisons=[("Tcell", "Bcell")])

    assert len(configs) == 3
    assert all(os.path.isabs(c) and os.path.isfile(c) for c in configs)

    ymls = {os.path.basename(os.path.dirname(c)): load_yaml(c) for c in configs}
    assert set(ymls) == {"Bcell", "Tcell", "Tcell_vs_Bcell"}

    for group in ["Bcell", "Tcell"]:
        bigwig = ymls[group]["footprint"]["score_bigwig"]
        assert isinstance(bigwig, str)
        assert bigwig.endswith(f"{group}_footprints.bw")

    # comparison order is kept
    bigwigs = ymls["Tcell_vs_Bcell"]["footprint"]["score_bigwig"]
    assert [os.path.basename(b) for b in bigwigs] == ["Tcell_footprints.bw", "Bcell_footprints.bw"]
    assert all(os.path.isabs(b) for b in bigwigs)

    outputs = [yml["run_params"]["output"] for yml in ymls.values()]
    assert len(set(outputs)) == 3

    for yml in ymls.values():
        assert os.path.isabs(yml["run_params"]["output"])
        for key in ["peak_bed", "genome_fasta", "motif_file"]:
            assert os.path.isabs(yml["footprint"][key])
        assert os.path.isabs(yml["annotation"]["gtf"])

    # subset of groups
    configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis_bcell"), groups=["Bcell"])
    assert len(configs) == 1


@pytest.mark.parametrize("kwargs", [{"groups": ["Xcell"]},
                                    {"comparisons": [("Bcell", "Xcell")]}])
def test_prepare_denis_unknown_group(tobias_config, tmp_path, kwargs):
    """Test prepare_denis fails on unknown group names before writing anything."""

    output = tmp_path / "denis"
    with pytest.raises(ValueError):
        denis.prepare_denis(tobias_config, str(output), **kwargs)

    assert not output.exists()


def test_prepare_denis_missing_files(tobias_config, tmp_path, caplog, add_logger_handler):
    """Test prepare_denis warns about missing input files."""

    tobias_out = tmp_path / "tobias_output"
    missing_bw = tobias_out / "footprinting" / "Bcell_footprints.bw"
    missing_bed = tobias_out / "peak_calling" / "all_merged.bed"
    missing_bw.unlink()
    missing_bed.unlink()

    with add_logger_handler(denis.logger, caplog.handler):
        configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"))

    assert len(configs) == 2
    assert all(os.path.isfile(c) for c in configs)

    warnings = [msg for _, level, msg in caplog.record_tuples if level == logging.WARNING]
    assert any(str(missing_bw) in msg for msg in warnings)
    assert any(str(missing_bed) in msg for msg in warnings)


def test_prepare_denis_motif_file(tobias_config, tmp_path):
    """Test the default motif file and its override."""

    tobias_out = tmp_path / "tobias_output"
    configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"), groups=["Bcell"])
    assert load_yaml(configs[0])["footprint"]["motif_file"] == str(tobias_out / "motifs" / "all_motifs.txt")

    motif_file = tmp_path / "my_motifs.txt"
    motif_file.touch()
    configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"), groups=["Bcell"],
                                  motif_file=str(motif_file))
    assert load_yaml(configs[0])["footprint"]["motif_file"] == str(motif_file)


def test_prepare_denis_peaks_gtf(tobias_config, tmp_path):
    """Test the peak bed path and the gtf from the TOBIAS config and its override."""

    tobias_out = tmp_path / "tobias_output"
    configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"), groups=["Bcell"])
    yml = load_yaml(configs[0])
    assert yml["footprint"]["peak_bed"] == str(tobias_out / "peak_calling" / "all_merged.bed")
    assert yml["annotation"]["gtf"] == str(tmp_path / "genes.gtf")

    gtf = tmp_path / "other.gtf"
    gtf.touch()
    configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"), groups=["Bcell"], gtf=str(gtf))
    assert load_yaml(configs[0])["annotation"]["gtf"] == str(gtf)
