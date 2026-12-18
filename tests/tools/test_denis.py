"""Tests for usage of DENIS within the sc framework."""
import os
import gzip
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


def test_prepare_denis_relative_paths(tobias_config, tmp_path, monkeypatch):
    """Test relative paths in a TOBIAS config resolve against the yaml directory, not the cwd."""

    conf = load_yaml(tobias_config)
    conf["run_info"]["output"] = "tobias_output"
    conf["run_info"]["fasta"] = "genome.fa"
    conf["run_info"]["gtf"] = "genes.gtf"
    with open(tobias_config, "w") as f:
        yaml.dump(conf, f)

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"), groups=["Bcell"])
    yml = load_yaml(configs[0])

    assert yml["footprint"]["score_bigwig"] == str(tmp_path / "tobias_output" / "footprinting" / "Bcell_footprints.bw")
    assert yml["footprint"]["peak_bed"] == str(tmp_path / "tobias_output" / "peak_calling" / "all_merged.bed")
    assert yml["footprint"]["genome_fasta"] == str(tmp_path / "genome.fa")
    assert yml["annotation"]["gtf"] == str(tmp_path / "genes.gtf")


def test_prepare_denis_missing_files(tobias_config, tmp_path, caplog, add_logger_handler):
    """Test prepare_denis warns about missing input files."""

    tobias_out = tmp_path / "tobias_output"
    missing_bw = tobias_out / "footprinting" / "Bcell_footprints.bw"
    missing_bed = tobias_out / "peak_calling" / "all_merged.bed"
    missing_fasta = tmp_path / "genome.fa"
    missing_gtf = tmp_path / "genes.gtf"
    for path in [missing_bw, missing_bed, missing_fasta, missing_gtf]:
        path.unlink()

    with add_logger_handler(denis.logger, caplog.handler):
        configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"))

    assert len(configs) == 2
    assert all(os.path.isfile(c) for c in configs)

    warnings = [msg for _, level, msg in caplog.record_tuples if level == logging.WARNING]
    for path in [missing_bw, missing_bed, missing_fasta, missing_gtf]:
        assert any(str(path) in msg for msg in warnings)


def test_prepare_denis_self_comparison(tobias_config, tmp_path, caplog, add_logger_handler):
    """Test prepare_denis warns about a comparison of a group with itself."""

    with add_logger_handler(denis.logger, caplog.handler):
        configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"), comparisons=[("Bcell", "Bcell")])

    assert len(configs) == 3

    warnings = [msg for _, level, msg in caplog.record_tuples if level == logging.WARNING]
    assert any("Bcell_vs_Bcell" in msg for msg in warnings)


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


def test_prepare_denis_skip_motif_gtf(tobias_config, tmp_path, caplog, add_logger_handler):
    """Test an empty motif file and gtf skip the TOBIAS defaults and their file check."""

    with add_logger_handler(denis.logger, caplog.handler):
        configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"), groups=["Bcell"],
                                      motif_file="", gtf="")

    yml = load_yaml(configs[0])
    assert yml["footprint"]["motif_file"] == ""
    assert yml["annotation"]["gtf"] == ""

    warnings = [msg for _, level, msg in caplog.record_tuples if level == logging.WARNING]
    assert not any("all_motifs.txt" in msg or "genes.gtf" in msg for msg in warnings)


def test_prepare_denis_gz_fasta(tobias_config, tmp_path, caplog, add_logger_handler):
    """Test a gzipped fasta is decompressed once and reused."""

    content = b">chr1\nACGTACGT\n"
    gz_fasta = tmp_path / "genome.fa.gz"
    with gzip.open(gz_fasta, "wb") as f:
        f.write(content)

    config = load_yaml(tobias_config)
    config["run_info"]["fasta"] = str(gz_fasta)
    with open(tobias_config, "w") as f:
        yaml.dump(config, f)

    output = tmp_path / "denis"
    configs = denis.prepare_denis(tobias_config, str(output), comparisons=[("Tcell", "Bcell")])

    fasta = output / "genome" / "genome.fa"
    assert all(load_yaml(c)["footprint"]["genome_fasta"] == str(fasta) for c in configs)
    assert fasta.read_bytes() == content
    assert not (output / "genome" / "genome.fa.tmp").exists()

    # second call reuses the decompressed fasta
    mtime = os.path.getmtime(fasta)
    with add_logger_handler(denis.logger, caplog.handler):
        denis.prepare_denis(tobias_config, str(output))

    assert os.path.getmtime(fasta) == mtime
    infos = [msg for _, level, msg in caplog.record_tuples if level == logging.INFO]
    assert any(str(fasta) in msg and "reuse" in msg for msg in infos)


def test_prepare_denis_without_tobias(tmp_path):
    """Test prepare_denis with independently given files and no TOBIAS config."""

    for name in ["A.bw", "B.bw", "peaks.bed", "genome.fa", "motifs.txt", "genes.gtf"]:
        (tmp_path / name).touch()
    bigwigs = {"A": str(tmp_path / "A.bw"), "B": str(tmp_path / "B.bw")}

    output = tmp_path / "denis"
    configs = denis.prepare_denis(None, str(output),
                                  bigwigs=bigwigs,
                                  peak_bed=str(tmp_path / "peaks.bed"),
                                  fasta=str(tmp_path / "genome.fa"),
                                  comparisons=[("A", "B")])

    ymls = {os.path.basename(os.path.dirname(c)): load_yaml(c) for c in configs}
    assert set(ymls) == {"A", "B", "A_vs_B"}

    for yml in ymls.values():
        assert yml["footprint"]["peak_bed"] == str(tmp_path / "peaks.bed")
        assert yml["footprint"]["genome_fasta"] == str(tmp_path / "genome.fa")
        assert yml["footprint"]["motif_file"] == ""
        assert yml["annotation"]["gtf"] == ""

    assert ymls["A"]["footprint"]["score_bigwig"] == bigwigs["A"]
    assert ymls["A_vs_B"]["footprint"]["score_bigwig"] == [bigwigs["A"], bigwigs["B"]]

    # given motif file and gtf are written
    configs = denis.prepare_denis(None, str(output),
                                  bigwigs=bigwigs,
                                  peak_bed=str(tmp_path / "peaks.bed"),
                                  fasta=str(tmp_path / "genome.fa"),
                                  motif_file=str(tmp_path / "motifs.txt"),
                                  gtf=str(tmp_path / "genes.gtf"),
                                  groups=["A"])
    yml = load_yaml(configs[0])
    assert yml["footprint"]["motif_file"] == str(tmp_path / "motifs.txt")
    assert yml["annotation"]["gtf"] == str(tmp_path / "genes.gtf")


@pytest.mark.parametrize("missing", ["bigwigs", "peak_bed", "fasta"])
def test_prepare_denis_without_tobias_missing_input(tmp_path, missing):
    """Test prepare_denis without TOBIAS config fails on a missing required input."""

    kwargs = {"bigwigs": {"A": "A.bw"}, "peak_bed": "peaks.bed", "fasta": "genome.fa"}
    del kwargs[missing]

    output = tmp_path / "denis"
    with pytest.raises(ValueError, match=missing):
        denis.prepare_denis(None, str(output), **kwargs)

    assert not output.exists()


def test_prepare_denis_without_tobias_errors(tmp_path):
    """Test prepare_denis without TOBIAS config names all missing inputs and fails on unknown groups."""

    output = tmp_path / "denis"
    with pytest.raises(ValueError) as err:
        denis.prepare_denis(None, str(output))

    for name in ["bigwigs", "peak_bed", "fasta"]:
        assert name in str(err.value)

    with pytest.raises(ValueError):
        denis.prepare_denis(None, str(output), bigwigs={"A": "A.bw"}, peak_bed="peaks.bed", fasta="genome.fa",
                            groups=["Xcell"])

    assert not output.exists()


def test_prepare_denis_tobias_overrides(tobias_config, tmp_path):
    """Test given peak bed and bigwigs override and extend the TOBIAS derived files."""

    for name in ["custom.bed", "custom.bw", "mono.bw"]:
        (tmp_path / name).touch()
    tobias_out = tmp_path / "tobias_output"

    configs = denis.prepare_denis(tobias_config, str(tmp_path / "denis"),
                                  peak_bed=str(tmp_path / "custom.bed"),
                                  bigwigs={"Tcell": str(tmp_path / "custom.bw"), "Mono": str(tmp_path / "mono.bw")},
                                  comparisons=[("Mono", "Bcell")])

    ymls = {os.path.basename(os.path.dirname(c)): load_yaml(c) for c in configs}
    assert set(ymls) == {"Bcell", "Tcell", "Mono", "Mono_vs_Bcell"}

    for yml in ymls.values():
        assert yml["footprint"]["peak_bed"] == str(tmp_path / "custom.bed")

    bcell_bw = str(tobias_out / "footprinting" / "Bcell_footprints.bw")
    assert ymls["Bcell"]["footprint"]["score_bigwig"] == bcell_bw
    assert ymls["Tcell"]["footprint"]["score_bigwig"] == str(tmp_path / "custom.bw")
    assert ymls["Mono"]["footprint"]["score_bigwig"] == str(tmp_path / "mono.bw")
    assert ymls["Mono_vs_Bcell"]["footprint"]["score_bigwig"] == [str(tmp_path / "mono.bw"), bcell_bw]
