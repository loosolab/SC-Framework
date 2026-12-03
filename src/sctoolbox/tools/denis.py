"""Tools for DENIS usage."""
import yaml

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
