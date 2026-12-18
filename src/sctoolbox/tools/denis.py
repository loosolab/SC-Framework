"""Tools for DENIS usage."""
import yaml
import os
import gzip
import shutil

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
def prepare_denis(tobias_config: Optional[str] = None,  # noqa: C901
                  output: str = "DENIS_output",
                  groups: Optional[list[str]] = None,
                  comparisons: Optional[list[tuple[str, str]]] = None,
                  motif_file: Optional[str] = None,
                  gtf: Optional[str] = None,
                  email: Optional[str] = None,
                  fasta: Optional[str] = None,
                  tobias_output: Optional[str] = None,
                  threads: Optional[int] = None,
                  bigwigs: Optional[dict[str, str]] = None,
                  peak_bed: Optional[str] = None,
                  **overrides: dict) -> list[str]:
    """
    Prepare DENIS runs from the output of a TOBIAS run or from independently given files.

    Writes one `DENIS <https://github.com/loosolab/denis>`_ config per group and per comparison. The expected input is
    a finished TOBIAS run, which provides the footprint scores, peaks, motifs, genome and gtf. Every path can also be
    given independently, either to replace the TOBIAS derived file or without a TOBIAS run at all. Without ``tobias_config``,
    ``bigwigs``, ``peak_bed`` and ``fasta`` are required.
    Each config is written to ``<output>/<run>/config.yml``, where ``<run>`` is the group name or ``<A>_vs_<B>`` for a
    comparison, and ``<output>/<run>`` is the output directory of that DENIS run. Missing input files are reported as a
    warning, so the configs can be written before TOBIAS has finished.

    Parameters
    ----------
    tobias_config : Optional[str], default None
        Path to the TOBIAS config yaml. Relative paths in the config are resolved against the directory of the yaml.
        If None, the input files are taken from ``bigwigs``, ``peak_bed``, ``fasta``, ``motif_file`` and ``gtf`` only.
    output : str, default 'DENIS_output'
        Directory to write the DENIS configs to.
    groups : Optional[list[str]], default None
        Groups to run DENIS on: TOBIAS conditions (keys of ``data`` in the TOBIAS config) or keys of ``bigwigs``.
        If None, all groups are used.
    comparisons : Optional[list[tuple[str, str]]], default None
        Pairs of groups (TOBIAS conditions or keys of ``bigwigs``) to run DENIS with differential scoring on.
        A pair ``(A, B)`` finds footprints unique to or stronger in A than in B, so the order matters: ``(B, A)`` finds those of B.
        If None, no comparison is run.
    motif_file : Optional[str], default None
        Path to a file of known motifs. If None, ``<tobias output>/motifs/all_motifs.txt`` is used.
        Without ``tobias_config`` or if set to ``""``, it is left unset, so the extraction of unknown footprints is skipped.
    gtf : Optional[str], default None
        Path to gtf file. If None, the gtf of the TOBIAS config is used.
        Without ``tobias_config`` or if set to ``""``, it is left unset, so the annotation is skipped.
    email : Optional[str], default None
        Email needed to fetch NCBI data. If None, the GO enrichment is skipped.
    fasta : Optional[str], default None
        Path to the genome fasta file. If None, the fasta of the TOBIAS config is used. Required without ``tobias_config``.
        A gzipped fasta (``.gz``) is decompressed once to ``<output>/genome/`` and reused by later calls.
    tobias_output : Optional[str], default None
        Path to the TOBIAS output directory. If None, the output of the TOBIAS config is used.
        Ignored without ``tobias_config``.
    threads : Optional[int], default None
        Number of threads to use. Set None to use settings.get_threads.
    bigwigs : Optional[dict[str, str]], default None
        Footprint score bigwig per group, as a dict of group name to path. With ``tobias_config``, a name that is a TOBIAS
        condition replaces its bigwig ``<tobias output>/footprinting/<condition>_footprints.bw`` and a new name is added
        as a group. Required without ``tobias_config``.
    peak_bed : Optional[str], default None
        Path to the peak bed file. If None, ``<tobias output>/peak_calling/all_merged.bed`` is used.
        Required without ``tobias_config``.
    **overrides : dict
        Change any other DENIS parameter in all configs. See ``**overrides`` of :func:`write_DENIS_config`.

    Returns
    -------
    list[str]
        Absolute paths to the written DENIS config files.

    Raises
    ------
    ValueError
        If ``tobias_config`` is None and any of ``bigwigs``, ``peak_bed`` or ``fasta`` is missing.
        If a name in groups or comparisons is not a known group.
    """
    if tobias_config is not None:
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
        if peak_bed is None:
            peak_bed = os.path.join(tobias_output, "peak_calling", "all_merged.bed")

        # Given bigwigs replace or extend the footprint scores of the TOBIAS conditions
        tobias_bigwigs = {cond: os.path.join(tobias_output, "footprinting", f"{cond}_footprints.bw") for cond in tobias_conf["data"]}
        bigwigs = tobias_bigwigs | (bigwigs or {})
    else:
        missing = [name for name, value in [("bigwigs", bigwigs), ("peak_bed", peak_bed), ("fasta", fasta)] if value is None]
        if missing:
            raise ValueError(f"Without a TOBIAS config the following parameters are required: {missing}")

    # Make paths absolute
    bigwigs = {cond: os.path.abspath(path) for cond, path in bigwigs.items()}
    peak_bed = os.path.abspath(peak_bed)
    fasta = os.path.abspath(fasta)
    # an empty string skips the motif file or gtf and is kept as is
    if motif_file:
        motif_file = os.path.abspath(motif_file)
    if gtf:
        gtf = os.path.abspath(gtf)
    output = os.path.abspath(output)

    # Validate groups and comparisons
    conditions = list(bigwigs)
    if groups is None:
        groups = conditions
    if comparisons is None:
        comparisons = []

    unknown = [name for name in groups + [name for pair in comparisons for name in pair] if name not in conditions]
    if unknown:
        raise ValueError(f"Unknown group(s): {unknown}. Valid groups are: {conditions}")

    # Decompress a gzipped fasta once, DENIS needs an uncompressed genome
    if fasta.endswith(".gz"):
        unzipped_fasta = os.path.join(output, "genome", os.path.basename(fasta)[:-3])
        if os.path.exists(unzipped_fasta):
            logger.info(f"Decompressed fasta '{unzipped_fasta}' already exists and is reused.")
        else:
            utils.io.create_dir(unzipped_fasta)
            # write to a temporary file first so an interrupted run does not leave a truncated fasta that is reused
            tmp_fasta = unzipped_fasta + ".tmp"
            with gzip.open(fasta, "rb") as f_in, open(tmp_fasta, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            os.replace(tmp_fasta, unzipped_fasta)
            logger.info(f"Decompressed fasta to '{unzipped_fasta}'")
        fasta = unzipped_fasta

    # Check the input files
    used = set(groups) | {name for pair in comparisons for name in pair}
    input_files = [bigwigs[cond] for cond in conditions if cond in used] + [peak_bed, fasta]
    input_files += [path for path in [motif_file, gtf] if path]
    for path in input_files:
        if not os.path.exists(path):
            logger.warning(f"Input file '{path}' does not exist. Make sure it is present before running DENIS.")

    for a, b in comparisons:
        if a == b:
            logger.warning(f"Comparison '{a}_vs_{b}' compares a group with itself. The differential scores cancel out, so DENIS will find no footprints.")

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
