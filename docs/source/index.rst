Welcome to the documentation of the single cell framework!
==========================================================

.. image:: image/sc_framework_overview.png
   :width: 800

.. image:: https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.11065517-blue
   :target: https://doi.org/10.5281/zenodo.11065517
   :alt: Zenodo DOI 10.5281/zenodo.11065517

.. image:: https://img.shields.io/badge/iScience-10.1016%2Fj.isci.2026.116631-blue
   :target: https://doi.org/10.1016/j.isci.2026.116631
   :alt: iScience DOI 10.1016/j.isci.2026.116631

.. image:: https://gitlab.gwdg.de/loosolab/software/sc_framework/-/badges/release.svg
   :target: https://github.com/loosolab/SC-Framework/releases
   :alt: SC-Framework Release

.. image:: https://gitlab.gwdg.de/loosolab/software/sc_framework/badges/main/coverage.svg?key_text=coverage&key_width=70
   :alt: Test coverage

.. image:: https://gitlab.gwdg.de/loosolab/software/sc_framework/badges/main/pipeline.svg?ignore_skipped=true
   :alt: Pipeline status

.. image:: https://gitlab.gwdg.de/loosolab/software/sc_framework/badges/nightly/pipeline.svg?key_text=nightly
   :target: https://gitlab.gwdg.de/loosolab/software/sc_framework/-/pipelines?ref=nightly
   :alt: Nightly pipeline status

.. image:: https://img.shields.io/badge/Software-green?label=FAIR
   :target: https://fairsoftwarechecklist.net/v0.2?f=31&a=32113&i=32311&r=133
   :alt: FAIR checklist

.. image:: https://img.shields.io/pypi/v/SC-Framework.svg?style=plastic
   :target: https://pypi.org/project/SC-Framework/
   :alt: PyPI Version

.. image:: https://img.shields.io/pypi/dm/SC-Framework.svg?style=plastic
   :target: https://pypi.python.org/pypi/SC-Framework/
   :alt: PyPI download month

**Visit the SC-Framework on** `GitHub <https://github.com/loosolab/SC-Framework>`_ **!** Development and CI take place on `GitLab <https://gitlab.gwdg.de/loosolab/software/sc_framework>`_; GitHub is the public mirror and the place for external issues and contributions (`GitHub issues <https://github.com/loosolab/SC-Framework/issues>`_).

SC-Framework
------------

SC-Framework is a FAIR-oriented, semi-interactive Python environment for reproducible single-cell analysis. It combines reusable analysis functions with structured Jupyter notebook workflows for single-cell RNA and ATAC data in general (e.g. scRNA-seq and scATAC-seq) as well as multi-omics data, supporting transparent, configurable and scalable analyses from data preparation to downstream interpretation.

Quickstart
----------

**Prerequisites: A** `Jupyter Notebook Server <https://jupyter.org/>`_ **and** `Mamba <https://mamba.readthedocs.io/en/latest/index.html>`_ **(or Conda).**

Create and activate the SC-Framework environment (downloaded from our GitHub repository).

.. code-block:: bash

  curl -L -o sctoolbox_env.yml "https://raw.githubusercontent.com/loosolab/SC-Framework/main/sctoolbox_env.yml"
  mamba env create -f sctoolbox_env.yml
  mamba activate sctoolbox

Install the package from PyPI. We recommend to install into a conda environment.

.. code-block:: bash

  pip install SC-Framework[all]

Setup a jupyter kernel.

.. code-block:: bash

  python -m ipykernel install --user --name sctoolbox --display-name "sctoolbox"

Download the notebooks.

.. code-block:: bash

   SCF-analysis-setup -p </preexiting/path/to/experiment/> -n <name> -m <rna|atac>

Finally, open your Jupyter server, follow the notebook download path (``-p`` from above) and start the analysis.

Other links
-----------

Interested in our group and our projects? :)

- `Homepage <https://github.molgen.mpg.de/pages/loosolab/www/index.html>`_
- `GitHub <https://github.com/loosolab>`_
- `CPI Repository <https://bioinformatics.mpi-bn.mpg.de/bcu-repository-bn/home>`_
- `Bulk Pipelines <https://loosolab.pages.gwdg.de/software/bulk_pipelines/>`_
- `Bluesky <https://web-cdn.bsky.app/profile/did:plc:lsrycjv2xlemztqd5ayi3jho>`_
- `X <https://x.com/loosolab>`_
- `YouTube <https://www.youtube.com/@loosolab>`_
- `Contact <https://github.molgen.mpg.de/pages/loosolab/www/contact/>`_

.. toctree::
   :maxdepth: 2
   :caption: Contents:
   :hidden:

   introduction
   how_to_start
   tutorials/index
   notebooks
   guidance
   API/index
   CHANGES
   faq
   cite
   development
