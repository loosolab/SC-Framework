"""Tests for usage of DENIS within the sc framework."""
import pytest
import sctoolbox.tools.denis as denis
import yaml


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
