"""Tools for DENIS usage."""
import yaml
import os

import sctoolbox.utils as utils

from beartype import beartype
from beartype.typing import Optional, Union

from sctoolbox.tools.tobias import _SpaceDumper
from sctoolbox._settings import settings
logger = settings.logger


@beartype
def write_DENIS_config(out_path: str,
                       score_bigwig: Union[str, list[str]],
                       peak_bed: str,
                       genome_fasta: str,
                       output: str,
                       motif_file: Optional[str] = None,
                       gtf: Optional[str] = None,
                       email: Optional[str] = None,
                       threads: Optional[int] = None,
                       **overrides: dict) -> None:
    """
    Write a DENIS config file from footprint scores, peaks and genome.

    `DENIS <https://github.com/loosolab/denis>`_ (DE Novo motIf diScovery) is a Snakemake pipeline that extracts footprints
    from continuous binding scores (e.g. TOBIAS footprint scores) and runs de novo motif discovery on them
    (publication: `doi:10.1038/s41598-024-59989-2 <https://doi.org/10.1038/s41598-024-59989-2>`_).
    The config contains all parameters of the DENIS default config (``config.yml`` in the repository),
    so it can be edited before running DENIS.

    Parameters
    ----------
    out_path : str
        Path to output yaml file.
    score_bigwig : Union[str, list[str]]
        Path to the footprint score bigwig, or a list of two bigwigs for differential scoring.
        For differential scoring DENIS subtracts the scores of the second file from the first and keeps the score of the first
        file only where it is higher. Footprints are therefore searched only where binding is unique to or stronger in the first file,
        so the order matters: ``[A, B]`` finds footprints specific to A, ``[B, A]`` those specific to B.
    peak_bed : str
        Path to the peak bed file.
    genome_fasta : str
        Path to the uncompressed genome fasta file.
    output : str
        Output directory of the DENIS run.
    motif_file : Optional[str], default None
        Path to a file of known motifs. If None, the extraction of unknown footprints is skipped.
    gtf : Optional[str], default None
        Path to gtf file. If None, the annotation is skipped.
    email : Optional[str], default None
        Email needed to fetch NCBI data. If None, the GO enrichment is skipped.
    threads : Optional[int], default None
        Number of threads to use. Set None to use settings.get_threads.
    **overrides : dict
        Change any other DENIS parameter. The keyword is the name of a top-level config section, the value a dict of
        parameters to set in that section. Valid sections are ``run_params``, ``footprint``, ``motif``, ``evaluation``,
        ``annotation`` and ``go_enrichment``. See ``config.yml`` in the DENIS repository for all parameters and their meaning.
        Sections with subsections (``motif``: ``discovery``, ``known``, ``processing``; ``evaluation``: ``motif``, ``rescan``)
        are merged one level deeper, so only the given parameters change and the other defaults are kept.
        Overrides are applied last and win over the explicit arguments above (e.g. ``threads``).
        For example, ``footprint={"min_size": 6}, motif={"discovery": {"retry": 3, "maxsites": 1000}}``.

    Raises
    ------
    ValueError
        If an override names a section that is not part of the DENIS config.
    """
    if threads is None:
        threads = settings.get_threads()

    # Default DENIS config
    data = {}
    data["run_params"] = {"output": output}
    data["footprint"] = {"genome_fasta": genome_fasta,
                         "score_bigwig": score_bigwig,
                         "peak_bed": peak_bed,
                         "motif_file": motif_file if motif_file is not None else "",
                         "extend_region": 100,
                         "min_local_height": 0.05,
                         "percentile_slope": 35,
                         "min_size": 4,
                         "max_size": 100,
                         "min_score": 0.5,
                         "gap": 10,
                         "gap_depth": 0.2,
                         "moods_threshold": 0.00005}
    data["motif"] = {"discovery": {"retry": 10,
                                   "escape_method": "strongest",
                                   "knee_function": "linear",
                                   "keep_all": True,
                                   "threads": threads,
                                   "min_len": 4,
                                   "max_len": 10,
                                   "e_value": 0.05,
                                   "mod": "anr",
                                   "objfun": "classic",
                                   "nmotifs": 30,
                                   "minsites": 2,
                                   "maxsites": 2000,
                                   "maxiter": -1},
                     "known": {"shuffle": False,
                               "quantity": 15,
                               "motifs": None},
                     "processing": {"threshold": 0.5,
                                    "dpi": 300}}
    data["evaluation"] = {"motif": {"top_x": 10},
                          "rescan": {"pvalue": 0.0001,
                                     "cores": threads,
                                     "split": 100}}
    data["annotation"] = {"gtf": gtf if gtf is not None else "",
                          "config_template": "uropa_template.json",
                          "annotate": [".+"],
                          "threads": threads,
                          "flags": ""}
    data["go_enrichment"] = {"email": email if email is not None else ""}

    # Merge overrides into their sections
    unknown = [section for section in overrides if section not in data]
    if unknown:
        raise ValueError(f"Unknown DENIS config section(s): {unknown}. Valid sections are: {list(data)}")

    for section, params in overrides.items():
        for key, value in params.items():
            if isinstance(value, dict) and isinstance(data[section].get(key), dict):
                data[section][key].update(value)
            else:
                data[section][key] = value

    # Write dict to yaml file
    with open(out_path, 'w') as f:
        yaml.dump(data, f, Dumper=_SpaceDumper, default_flow_style=False, sort_keys=False)

    logger.info(f"Wrote DENIS config yaml to '{out_path}'")


@beartype
def prepare_denis(tobias_config: str,  # noqa: C901
                  output: str,
                  groups: Optional[list[str]] = None,
                  comparisons: Optional[list[tuple[str, str]]] = None,
                  motif_file: Optional[str] = None,
                  gtf: Optional[str] = None,
                  email: Optional[str] = None,
                  fasta: Optional[str] = None,
                  tobias_output: Optional[str] = None,
                  threads: Optional[int] = None,
                  **overrides: dict) -> list[str]:
    """
    Prepare DENIS runs from the output of a TOBIAS run.

    Writes one `DENIS <https://github.com/loosolab/denis>`_ config per group and per comparison, based on the footprint
    scores, peaks and motifs of a finished TOBIAS run. Each config is written to ``<output>/<run>/config.yml``,
    where ``<run>`` is the group name or ``<A>_vs_<B>`` for a comparison, and ``<output>/<run>`` is the output directory
    of that DENIS run. Missing input files are reported as a warning, so the configs can be written before TOBIAS has finished.

    Parameters
    ----------
    tobias_config : str
        Path to the TOBIAS config yaml. Relative paths in the config are resolved against the directory of the yaml.
    output : str
        Directory to write the DENIS configs to.
    groups : Optional[list[str]], default None
        TOBIAS conditions (keys of ``data`` in the TOBIAS config) to run DENIS on. If None, all conditions are used.
    comparisons : Optional[list[tuple[str, str]]], default None
        Pairs of TOBIAS conditions to run DENIS with differential scoring on.
        A pair ``(A, B)`` finds footprints unique to or stronger in A than in B, so the order matters: ``(B, A)`` finds those of B.
        If None, no comparison is run.
    motif_file : Optional[str], default None
        Path to a file of known motifs. If None, ``<tobias output>/motifs/all_motifs.txt`` is used.
    gtf : Optional[str], default None
        Path to gtf file. If None, the gtf of the TOBIAS config is used.
    email : Optional[str], default None
        Email needed to fetch NCBI data. If None, the GO enrichment is skipped.
    fasta : Optional[str], default None
        Path to the genome fasta file. If None, the fasta of the TOBIAS config is used.
    tobias_output : Optional[str], default None
        Path to the TOBIAS output directory. If None, the output of the TOBIAS config is used.
    threads : Optional[int], default None
        Number of threads to use. Set None to use settings.get_threads.
    **overrides : dict
        Change any other DENIS parameter in all configs. See ``**overrides`` of :func:`write_DENIS_config`.

    Returns
    -------
    list[str]
        Absolute paths to the written DENIS config files.

    Raises
    ------
    ValueError
        If a name in groups or comparisons is not a condition of the TOBIAS config.
    """
    with open(tobias_config) as f:
        tobias_conf = yaml.safe_load(f)

    # Take paths from the TOBIAS config unless given, relative paths are resolved against its directory
    config_dir = os.path.dirname(os.path.abspath(tobias_config))
    run_info = tobias_conf["run_info"]

    if tobias_output is None:
        tobias_output = os.path.join(config_dir, run_info["output"])
    if fasta is None:
        fasta = os.path.join(config_dir, run_info["fasta"])
    if gtf is None and run_info.get("gtf"):
        gtf = os.path.join(config_dir, run_info["gtf"])
    if motif_file is None:
        motif_file = os.path.join(tobias_output, "motifs", "all_motifs.txt")

    # Make paths absolute
    tobias_output = os.path.abspath(tobias_output)
    fasta = os.path.abspath(fasta)
    motif_file = os.path.abspath(motif_file)
    if gtf is not None:
        gtf = os.path.abspath(gtf)
    output = os.path.abspath(output)

    # Validate groups and comparisons
    conditions = list(tobias_conf["data"])
    if groups is None:
        groups = conditions
    if comparisons is None:
        comparisons = []

    unknown = [name for name in groups + [name for pair in comparisons for name in pair] if name not in conditions]
    if unknown:
        raise ValueError(f"Unknown TOBIAS condition(s): {unknown}. Valid conditions are: {conditions}")

    # Collect the input files
    bigwigs = {cond: os.path.join(tobias_output, "footprinting", f"{cond}_footprints.bw") for cond in conditions}
    peak_bed = os.path.join(tobias_output, "peak_calling", "all_merged.bed")

    used = set(groups) | {name for pair in comparisons for name in pair}
    for path in [bigwigs[cond] for cond in conditions if cond in used] + [peak_bed, motif_file]:
        if not os.path.exists(path):
            logger.warning(f"Input file '{path}' does not exist. Make sure it is present before running DENIS.")

    # Write one config per group and comparison
    runs = {group: bigwigs[group] for group in groups}
    runs.update({f"{a}_vs_{b}": [bigwigs[a], bigwigs[b]] for a, b in comparisons})

    configs = []
    for run, score_bigwig in runs.items():
        run_output = os.path.join(output, run)
        config_path = os.path.join(run_output, "config.yml")
        utils.io.create_dir(config_path)

        write_DENIS_config(config_path,
                           score_bigwig=score_bigwig,
                           peak_bed=peak_bed,
                           genome_fasta=fasta,
                           output=run_output,
                           motif_file=motif_file,
                           gtf=gtf,
                           email=email,
                           threads=threads,
                           **overrides)
        configs.append(config_path)

    return configs
