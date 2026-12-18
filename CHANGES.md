# Changelog

## 0.17.0 (in progress)
- add CITATION.cff, full publication reference, project resources, unified project description, repository roles and docs sitemap (#475)
- maintain software authors in CITATION.cff so they propagate to Zenodo releases (#481)
- add scheduled nightly pipeline on the latest release with status badge (#477)
- fix deprecation and other warnings (e.g. pandas 3, tqdm, scipy) and audit warning suppressions (#478)
- remove deprecated utils.creators functions and the python-gitlab dependency
- fix crash on alternative gene name columns with scanpy >= 1.12 (sc.anndata removed)
- re-enable the gene id conversion tests with mocked biomart requests
- drop Python 3.9 support (scipy >= 1.15 requires Python >= 3.10)
- remove dead code in predict_sex (anndata no longer stores np.matrix in X)
- add DENIS functions (#474)
- add run_consensus_deg for per-cluster consensus DGE (#479)
- add CellTypist and scANVI cell type annotation (reference or pretrained scvi-hub model via `run_scanvi_pretrained`), annotation comparison and selected-method reporting (#480)
- add save parameter to plot_heatmap (#480)
- add logging section to the development docs (#467)
- pin torch<2.16, which breaks the scvi-tools import via pyro-ppl

### Changes to notebooks
- replace deprecated pandas inplace and scvelo neighbor calls and fix AnnData view warnings (#478)
- add DENIS notebook as follow-up to TOBIAS (#474)
- add repository download section to the TOBIAS notebook (#474)
- add per-cluster consensus DGE section to group_markers (#479)
- add CellTypist, scANVI (reference or pretrained model, with model list), comparison and selection sections and method switches to the annotation notebook (#480)

## 0.16.0 (16-11-2026)
- add Palantir fate-probability projection, representative gene-trend panels, and report integration (!531)
- Palantir plots: unclipped gene-program y-limits, optional shared trend/cell y-scale (`trend_layer`), full per-cluster gene ranking, continuous colormap for results, uncluttered equal-probability label (!531)
- analyze_top_genes_communities: select the most variable HVGs (`highly_variable_rank` / `dispersions_norm`) instead of the first HVGs in `adata.var` order (!531)
- improve Palantir analysis, testing, reporting, and documentation (#443)
- replace the bioRxiv preprint badges with the published iScience article DOI, cite the article in the methods templates, and unify the Zenodo links on the all-versions DOI (#459)
- connectionPlot: Fix colormap by replacing deprecated function get_cmap (#462)
- document the development environment setup and the testing/linting dependency-groups in `development.rst`
- document the doc-string example conventions (`.. plot::` / `.. exec_code::`) and pre-code fixtures in `development.rst`
- refactor tests: consolidate duplicate fixtures into shared `conftest` files (tools, plotting, utils, settings), migrate RNA test data to `scanpy.datasets` (drop the bundled `adata_rna.rds`), reduce runtime by removing unused t-SNE and sharing expensive fixture builds, and document the fixture/test-data conventions in `development.rst` (#445)
- fix broken tests (missing scanpy import in multiomics, unbound `peaks_to_bins` result, and batch-label length in the norm_correct fixture)
- fix gitlab_download: replace the broken throttler rate limiter with a basic time.sleep and remove the throttler dependency
- reduce test-data size and mock S3 download to reduce runtime and size (#445)
- enables parallel test execution (#445)
- reduce test runtime hotspots, right-size fixture scopes, dedup fixtures/orphan data, and fix warnings (#445)
- pin the conda environment to Python >=3.9,<3.13 (#460)
- fix SCSA for Python >= 3.13
- fix gsea_dot top pathway selection (#457)
- prepare_for_cellxgene: added na check (#458)
- fix _filter_anndata: replacing eval to allow mathematical symbols in column names (#452)
- fix cut off slider number (#439)
- add obs_names_make_unique option to `sctoolbox.utils.assemblers.from_R` (#438)
- add `utils.adata.remove_group` function
- add additional parameters to `group_expression_boxplot()` (#456)
- add compatibility with pandas 3 and anndata 0.13 (!533)
- make pygenometracks an optional 'genometracks' extra to resolve the matplotlib conflict in .[all] (!533)
- drop the typing_extensions pin and exclude anndata 0.13.0 (!533)
- fix estimate_doublets hang when threads exceeds the number of groups (cap pool size) (!533)
- bump tqdm floor to >=4.68.4 for pandas 3 compatibility (!533)
- fix get_variable_features subsampling for pandas 3 (Series positional access via .iloc) and expose subsample_target (!533)
- fix estimate_doublets nulling .X under anndata 0.13 (delete only real layers, not all) (!533)
- bump palantir floor to >=1.4.5 for pandas 3 / anndata 0.13 compatibility (!533)
- add robust terminal-state handling, branch gene-program plotting, interactive embedding improvements, and extended Palantir tests (!531)
- Add gene expression scaling for planet plots (#466)
- save_h5ad: normalise uns '*_colors' to hex so Palantir results are writable (#470)
- replace `numpy.typing.NDArray` type hints with the expanded `np.ndarray[shape, dtype]` generic to fix beartype PEP 484 errors under numpy 2.5 (#469)
- document the `dev` dependency group in `development.rst`
- migrate to muon 0.1.9's explicit pull_obs for modality obs propagation and raise the muon floor
- vendor liana's explode_complexes, which is private as of liana 1.10.0
- add error and verbose parameters to validate_regions, which now owns the coordinate column normalization
- narrow validate_regions' coordinate_columns from Iterable[str] to np.ndarray | Sequence[str] | pd.Index | None
- annotate_adata: validate the coordinate columns instead of repairing adata.var
- rename the adata.var coordinate column stop to end (deprecated, removed in 0.18.0); a pre-rename object gains end alongside its retained stop
- annotate_adata: raise an explicit error when adata.var has fewer than three columns to infer coordinates from
- refresh the pytest filterwarnings allowlist (!541)
- fix the always-true assertion in test_bed_is_sorted (bitwise ~ instead of not) (!541)
- grouped_violin: implement the missing style="bar" branch (!541)
- run_scsa: write SCSA input/results to a per-call temp directory
- run_scsa: call SCSA via an argv list instead of a shell string
- run_scsa: inplace=False no longer writes adata.uns["SCSA"] on the input object
- run_scsa: select the top-scoring celltype row explicitly
- run_scsa: move the SCSA results from adata.uns["SCSA"] to adata.uns["sctoolbox"]["SCSA"]
- run_scsa: refresh the stale pandas downgrade note
- fix Palantir interactive plots, figure formats, and the gene-program Excel export (#443)
- add an `ax` parameter to `plot_fate_probability_projection`, an `eigvec_key` parameter to `select_early_cell`, and raise Palantir test coverage (#443)
- use modality-neutral titles, axis labels, and legends in the Palantir trend plots (#443)
- unpin docutils (#421)
- add_expr_to_obs: aggregate gene lists; raise on an existing column unless overwrite=True (#444)
- deprecate marker_genes.add_gene_expression in favour of add_expr_to_obs (#444)
- agg_feature_embedding: add overwrite parameter; keep an existing obs column when the name check fails (#444)
- agg_feature_embedding: store keep_score results on the input adata when gene_symbols is set (#444)
- plot_embedding, agg_feature_embedding: fix gene_symbols AttributeError (use anndata.utils.make_index_unique) (#444)
- add `sctoolbox.tools.hotspot` for Hotspot gene module analysis: representation/UMAP helpers, gene detection filter, `run_hotspot`, result plots, per-cell module assignment and Enrichr-based module enrichment (#142, !527)
- add `utils.adata.obs_subset` to subset an AnnData object by one or more obs column values (!527)
- save_h5ad: convert values in `adata.uns` that h5ad cannot write into strings before saving (!527)
- get_version_report: map import names to distribution names so packages installed under a different name (e.g. hotspot as hotspotsc) are reported correctly (!527)
- add Hotspot to the RNA method template (!527)
- add hotspotsc and harmonypy as dependencies (!527)
- fix `run_hotspot` module creation under pandas >= 3 (#455)
- fix read-only array in agg_feature_embedding gene_symbols test under pandas 3

### Changes to notebooks
- move three verbose Palantir cells into sctoolbox helper functions (#443)
- RNA+ATAC/99-report: show the Palantir per-branch program and trend grids in one row (!531)
- General/group_marker: Add gene expression scaling option for planet plots
- General/GSEA: Additional parameters for gsea_dot
- RNA: Add Hotspot notebook (0D_hotspot.ipynb) (#142)
- RNA/99-report: Add Hotspot slides (#142)

## 0.15.1 (15-05-2026)
- from_mtx: Fix read option when providing str instead of dict
- Reduce package build size (#448)
- link guidance.rst in the notebokks (#450)

### Changes to notebooks
- General/multiomics: Set plotly render option to notebook mode

## 0.15.0 (07-05-2026)
- Readthedocs overhaul (#312, #239, #351)
- add multi-factor batch correction support and add the scvi correction (#272)
- enhance `utils.assemblers.from_mtx(path)` to accept dicts (#367)
- implemented SCF-analysis-setup CLI (#437)
- implemented `sctoolbox.utils.creators.github_download`
- spellcheck the project
- fixed TypeError caused by non-string column names in `utils.adata._rec_search`
- Add function adjust_doublet_threshold
- move scvelo dependency to pyproject.toml (#423)
- integration of AMULET to find multiplets in single-cell ATAC-seq data (#260)
- fix values outside data range (#337)
- implement `utils.bioutils.peaks_to_bins` (#374)
- implement `tools.gsea.gene_set_enrichment` save_table parameter (#405)
- replace deprecated pkg_resources with importlib_resources (#432)
- migrate to ruff linting and lint more files (#420)
- prepare_for_cellxgene: Add "X_" to obsm keys if missing (#416)
- plot_embedding: Fix bug when setting color to list of length 1 (#402)
- gene_set_enrichment: Add deg_set_size to gene_set_enrichment (#396)
- label_genes: Add `show_mismatches` parameter (#404)
- get_package_versions: gets correct sctoolbox version (#410)
- Switch from setup.py to pyproject.toml
- QC: Allow groupby column values to be of type float and int (#391)
- Fix upset plot bug not handling a mix of grouped and global thresholds.
- gene_set_enrichment fix error with gene_sets parameter (#425)
- Remove support for louvain since the package is not maintained. (#426)
- fix scFates dependency issues (#390)
- Fix html build errors (#422)
- cleanup dependencies (#427)
- README: Update figure (#268)
- Added ConnectomeDB2025 csv file support for receptor ligand analysis (#398)
- fix logging issue causing error on save (#333)
- Pin scFates to >= 1.2.3 (#433)
- lint according to new D420 rule
- CI improvements
- add scanpy score feature including apoptosis,mito,ribo and cell cycle (#401)
- Add multiomics tools and plotting functions (#237)

### Changes to notebooks
- RNA/ATAC batch: enable multi-factor batch correction (#272)
- RNA/ATAC assembly: adjust for updated `from_mtx`
- add a number prefix to notebook output figures (#440)
- implemented the Palantir notebook
- Notebook 2: Show doubled threshold in plot and make it adjustable afterwards (#328)
- Notebooks 4: Fix blue input cell order
- RNA/02: Filter genes: Added check for label column (#430)
- Notebook 3: Add color_map option for pca quality plots
- GSEA: Add deg_set_size option to notebook
- RNA/02: Create 06_*_info.txt report file when no genes are filtered
- RNA/ATAC: always keep the norm layer (#411)
- ATAC/02: add peakqc references
- Pseudotime: Run tl.merge_empty_segments after tl.pseudotime
- Notebook 4: Fix report issue when reclustering (#431)
- Pilot: Implemented Pilot Notebook (#353)
- RNA Notebook 2: added apoptosis score and fixed section numbers (#401)
- General/annotation: utilize settings to define the repository path
- General: Add multiomics notebook (#237)

## 0.14.2 (24-11-2025)
- remove direct link dependencies to allow PyPI upload

## 0.14.1 (21-11-2025)
- pin statsmodels to >= 0.14.5

## 0.14.0 (21-11-2025)
- fix dimension reduction and neighbor graph overwritten by batch correction (#343)
- remove deprecated define_pc (replaced by propose_pcs)
- implemented dim_red
- fix docker image build (#400)
- connectionPlot: fix legend title issues (#369) and add parameters to edit the ranges displayed in the legends
- hairball plot: add colormap parameter
- cyclone plot: add restrict_to parameter (#314), fix color_max plot/colorbar mismatch (#373)
- fix sctoolbox.plotting.qc_filter.quality_violin warning (#347)
- fix sctoolbox.plotting.marker_genes.rank_genes_plot, "n_genes" and "var_names" are mutually exclusive (#315)
- sctoolbox.tools.download_data: s3_downloader, download_data add option to display progress bar
- add functions to download exemplary RNA and ATAC datasets (#376)
- implemented sctoolbox.utils.adata.tidy_layers
- prepare_atac_anndata: remove "path_h5ad" parameter (#335)
- fix pl.marker_genes.rank_genes_plot, "n_genes" and "var_names" are mutually exclusive (#315)
- fix tools.marker_genes.get_rank_genes_tables may overwrite sheets (#332)
- automate PyPi release
- implemented sctoolbox.utils.adata.tidy_layers (#363)
- fix error making assembly notebook mandatory when generating report (#383)
- replace "/" in AnnData before saving to avoid errors (#388)
- CI/CD split notebook job into ATAC and RNA
- sctoolbox.utils.bioutils._bed_is_sorted and _read_bedfile account for comment lines.
- migrate to numpy 2
- Fix error in bam_adata_ov if some reads do not contain the tag
- add advanced tutorial notebooks (!448)
- Add function from_R (#395)
- update analysis reports (#225, #392)

### Changes to notebooks
- temporarily remove the velocity notebook from testing (#397)
- update proportion_analysis notebook to be compatible with scanpro 0.4.0
- move gene annotation (clustering -> QC; #357)
- move HFV (QC -> normalization; #355)
- ATAC & RNA assembly: add section to adjust layers (#363)
- Allow multiple .rds/r.obj files to be read and merged into one adata (#395)
- renamed 0A2_ligand_receptor_differences.ipynb to 0A2_ligand_receptor_hub_genes.ipynb

## 0.13.5 (20-08-2025)
- fix pydeseq2 bug

## 0.13.4 (19-08-2025)
- implemented global thread settings
- fixed spelling mistake in title of predict cell cycle plot (#382)

## 0.13.3 (15-08-25)
- from_single_mtx: auto-adjust if the var/ obs file is one line of from the expected mtx
- add rasterization to reduce resource demand for big figures (plot_embedding, feature_per_group, search_umap-/ search_tnse_parameters, anndata_overview, pairwise_scatter)

## 0.13.2 (14-08-25)
- set bbknn(computation="cKDTree") and scanorama(approx=False) to fix issue with annoy package and processor architecture

## 0.13.1 (13-08-25)
- scrublet: use forkserver to start separate processes to enable multiprocessing (#380)
- enable AnnData write compression (this was default prior to AnnData version 0.6.16)

## 0.13.0 (08-08-25)
- predict_cell_cycle: implemented "gene_column" parameter
- restrict the maximum size of a figure (2^16 pixle)
- from_h5ad: expose concadata "label" parameter
- Add delete_obs and delete_var parameters to prepare_for_cellxgene() (#287)
- Add ability to use a peaks BED file to assemble var of ATAC-data (#346)
- set scanpy>=1.11 to fix run_rank_genes error (#331)
- GSEA: Revise gsea analysis: Bugfixes, save results into adata, rework plots (#345)
- Add column exists check to bioutils.pseudobulk_table (#356)
- Fix main title in receptor-ligand network plot (#358)
- load_h5ad(): warn if adata.raw is found. (#352)
- receptor-ligand: nan zscore to 0 (#302)
- adjust to altered scanpy.normalize_total behavior (#370)
- Add function to download tutorial data
- plot_pca_variance: add selected variance line; allow log-scale
- add global dpi setting
- implemented suppress_logging, get_version_report, plot_table, update_yml, generate_report
- Allow differential R-L plots to be asved as PDF
- receptor-ligand: adjust minimum line width in connectionPlot
- Added new notebook testdata and references. (partly #338)
- Improved flexibility in adata creation from mtx. (#365)
- lsi: fixed bug scaling the total variance explained to 100%

### Changes to notebooks
- velocity: Changed scvelo.read() to scanpy.read() in the velocity notebook due to deprecation (#344)
- General: prepare_for_cellxgene: Set mampok version to 3.0.6
- General: prepare_for_cellxgene: Add metadata parameter for mamplan correlation
- General: prepare_for_cellxgene: Add delete column option for .obs and .var
- RNA 02 QC: fixed bug causing initial var thresholds to be ignored
- General: pseudotime_analysis: color dendrogram for clustering instead of segment
- add layer option to notebooks that utilize the matrix (#342)
- pptreport integration:
    - 01-RNA
    - 02-RNA
    - 03-RNA
    - 04-RNA
    - 0A1-RNA receptor-ligand
    - 0A2-RNA receptor-ligand differences
    - 0B-RNA velocity notebook 
    - general group_markers
    - general pseudotime
    - general proportion
    - general GSEA
    - general annotation
    - 01-ATAC
    - 02-ATAC
    - 03-ATAC
    - 04-ATAC
- RNA: implemented report notebook
- General: annotation: add min_hits parameter
- RNA/ ATAC 03: allow to choose the number of computed PCs
- RNA/ ATAC 01: allow to choose batch name
- General: Move settings to config file
- velocity: Add missing save/embedding options
- atac_analysis: assembling: Changed to new testdata.
- ATAC: Implemented TOBIAS footprinting notebook
- General: Pseudotime: Remove threads parameter from dendrogram function

## 0.12.0 (19-12-24)
- add contrasts parameter to tools.marker_genes.run_deseq2
- tools.marker_genes.pairwise_rank_genes check minimum amount of groups
- cyclone fix shown top receptor/ligand genes
- hairball add node_size & node_label_size

### Changes to notebooks
- General: group_marker: set n_genes as top_n for get_rank_genes_tables
- ATAC 01 assembly: fix error when selecting the path_mtx (3rd) option (#326)
- General: prepare_for_cellxgene: set required mampok version to 3.0.5

## 0.11.0 (08-11-24)
- fix pl.embedding.plot_pca_variance() does not select all PCs using thr 100% (#309)
- feature_per_group remove empty axis (#312)
- fix get_rank_genes_tables return less than n_genes for filtered ranking
- fix _search_dim_red_parameters "ValueError: 'left' is not a valid value for loc"
- fix gseapy, louvain install outside of the docker image (#310)
- implemented plotting.embedding.agg_feature_embedding
- cleanup installation/ dependencies
- CI: Revert to installing mampok from main
- implement bgcolor cell-selection
- update readme
- add a bar plot to predict_cell_cycle (#301)

### Changes to notebooks
- add agg_feature_embedding to the group_marker notebook
- fix RNA:02 zebrafish gender suggestion (#311)
- revise 03_normalization_batch_correction notebook
- prepare_for_cellxgene: Add auth parameter
- use the bgcolor cell-selection in all notebooks

## 0.10.1 (17-09-24)
- temp fix pycirclize KeyError (until this is done https://github.com/moshi4/pyCirclize/issues/75)
- fix .A1 deprecated

### Changes to notebooks
- rna/qc: add use_native parameter
- annotation: fix marker repo clone cell

## 0.10.0 (10-09-24)
- deseq2 (R) -> pydeseq2 (python)
- add MAD filtering as alternative to gaussian-mixture model (#261)
- enhance gene labelling (#38)
- replace deprecated ratelimiter with throttle (#288)
- Rename enrichr_marker_genes to gene_set_enrichment and add prerank as possible method.
- Added gsea_network plot function.
- add the markerRepo to our environment
- Add validation of Seurat objects before converting to anndata (#293)
- add UpSet plot for threshold comparison (#294)
- native scrublet bugfix (#297)
- fix planet_plot import
- reduce warnings (#299)
- fixed env issue

### Changes to notebooks
- expand marker_genes notebook for atac & move to general_notebooks
- add option to choose filter method in rna/qc notebook
- add alternative to interactive thresholds (#38)
- use sctoolbox.plotting.embedding.plot_embedding (#279)
- General: GSEA: Implemented gsea_network plot
- General: GSEA: Added option to run prerank(gsea) method instead of enrichr
- RNA: 05_receptor-ligand: Split input field into its corresponding sections
- ATAC: 04_clustering: Docu revision of the ATAC Clustering notebook (#300)
- RNA: 04_clustering: Docu revision of the RNA Clustering notebook (#300)
- General: annotation: Revise annotation notebook (#269)
- RNA: 02_QC: Docu revision of the RNA QC notebook (#296)
- ATAC: 01_assembling_anndata: Move ATAC metric to notebook 2
- RNA: 03_normalization_batch_correction revise docu and description (#298)

## 0.9.0 (02-08-24)
- Added denoising function using scAR to QC notebook
- added kwargs and check for quant folder in assemblers.from_quant (#280)
- GSEA: Fix library gene-set overlap by converting all gene names to uppercase
- pl.gsea.term_dotplot: Fix example; Fix index==None bug
- added additional qc metrics for ATAC-seq to the first notebook (#256)
- Pin ipywidget version to > 8.0.0 to fix interactive labels (qc notebooks)
- revised prepare_atac_anndata (#267)
- solved scanpy, matplotlib, pandas.. version conflict by temporarily removing scanpro (#257)
- added planet_plot for high dimensional anndata plotting (#221)
- implemented concadata, from_h5ad to load and combine from multiple .h5ad files (#224)
- ligand-receptor: connectionPlot new parameters (#255)
- pca-correlation: replace 'columns' with 'ignore' parameter, allowing to ignore numeric columns for pca correlation. (#228)
- restructured atac notebook 3 (normalization and batch correction) (#278)
- Fix minor docstring/example issues.
- added labels for the tsse aggregation plot (#271)
- Fix Notebook pipeline unable to fetch some archives (#284)
- refactored CICD unit testing by the test_cleanup merge (#215)
- label_genes now accepts custom genelists (#38)
- Add inplace parameter to tfidf function (#277)
- Update plot_group_embeddings() to also take numerical values, e.g. density
- expand marker_genes notebook for atac, move to general_notebooks, change deseq2(R) to pydeseq2(python)

### Changes to notebooks
- improvements in description and structure of atac and general notebooks (#144)
- added header parameter to option 2 in notebook 01_assembling_anndata (#280)
- added notebook versioning (#115)
- added load from multiple h5ad files to assembly notebooks (#224)
- restructured atac notebook 3 (normalization and batch correction) (#278)
- RNA: Notebook 4: Added density plotting for categorical qc columns.
- RNA: Notebook 4: Replaced sc.pl.embedding from scanpy with pl.embedding.plot_embedding from sctoolbox
- Cleanup internal notebook structure

## 0.8.0 (14-06-24)
- from_mtx: support more folder structures and variable file now optional (#234, #240)
- ligand-receptor: download_db added support for LIANA resources
- revised tsse scoring and fixed matplotlib version conflict (#257)
- add cyclone (pycirclize based plot) as hairball alternative (#223)
- remove legacy import structure
- implement lazy module loading 
- wrapped up native scrublet (#242, #150)
- prepare_for_cellxgene: Account for duplicate var indices
- added number of features to ATAC nb 3 and added combat as an available batch correct algorithm (#245)
- removed cleanup temp for the selfservice container (#258)

### Changes to notebooks
- rna/ atac more subset PC description
- rna/ atac clustering renamed "recluster" -> "revise cluster"
- Add GSEA notebook (#172)
- rna/atac assembly notebook update from_mtx (#234, #240)

## 0.7.0 (23-04-24)
- Added code examples for tools and utils (#140)
    - recluster 
    - group_heatmap
    - plot_venn
    - in_range
- Fix notebooks in readthedocs documentation (#220)
- Removed custom_marker_annotation script
- Disintegrated FLD scoring and added PEAKQC to setup.py (#233)
- fixed PCA-var plot not fitting into anndata_overview (#232)

### Changes to notebooks
- Overhaul RNA & ATAC notebooks structure (includes #207)
- Revise RNA notebook 4 recluster section (#201)

## 0.6.1 (28-03-24)
- Fix release pages by renaming the release-pages: job to pages:
- refactor move clean-orphaned-tags to new stage .post (#229)

## 0.6 (27-03-24)
- Fix unable to determine R_HOME error (#190)
- implemented propose_pcs to automatically select PCA components (#187)
- add correlation barplot to plot_pca_variance
- created correlation_matrix method by restructuring plot_pca_correlation
- Fix beartype issue with Lists and Iterables containing Literals (#227)
- CICD overhaul (#191)
- fixed notebook version in the env to 6.5.2 (#199, partly #44)

### Changes to notebooks
- Move proportion_analysis notebooks to general notebooks (#195 and #214)
- replace scanpy pseudotime with scFates in pseudotime_analysis notebook
- prepare_for_cellxgene: Adapt to new mampok version 2.0.9
- prepare_for_cellxgene: Allows the user to set an analyst manually (#213)
- rna 03_batch revision (#209, #202, #200, #152)
- 05_marker_genes: Complete Overhaul (#181)

## 0.5 (04-03-24)
- add receptor_genes & ligand_genes parameters to connectionPlot and decreased runtime
- readme update(#188)
- Fix error when writing adata converted from an R object (#205, #180)
- Marker Repo integration (#162)
- Set scvelo version to >=0.3.1 (#193)
- Added fa2 as dependency for pseudotime analysis
- anndata_overview: fix issue where colorbars for continuous data was not shown
- added ability to use highly variable features using the lsi() function (#165)
- removed deprecated group_heatmap, umap_pub (replaced by gene_expression_heatmap, plot_embedding)
- add doku page
- start change log

### Changes to notebooks
- rna assembly: refactor
- prepare_for_cellxgene: Added BN_public as possible deployment cluster (#192)
- 14_velocity_analysis: Remove duplicate parameter (#194)
- pseudotime_analysis: Save generated plots (#211)
- rna 03_batch: added qc metrics to overview plot

## 0.4 (31-1-24)
- Fix get_rank_genes_tables for groups without marker genes (#179)
- Bugfixes for CI jobs
- Fix check_changes pipeline
- Fix typos (#173 & #174)
- Include kwargs in utils.bioutils._overlap_two_bedfiles(#177)
- Implemented _add_path() to automatically add python path to environment
- added tests for _add_path() and _overlap_two_bedfiles() (#177)
- constraint ipywidgets version to 7.7.5 to fix the quality_violinplot() (#151)(#143)
- Add temp_dir to calc_overlap_fc.py (#167) and revised related functions
- more testing (mainly sctoolbox.tools) (#166)
- general text revisions

### Changes to notebooks
- Add pseudotime & velocity analysis notebooks (#164)
- Update receptor-ligand notebook (#176)
- Refactored annotate_genes() from ATAC-notebook 05 to 04 and removed 05 (#175)

## 0.3 (30-11-2023)
- Add parameter type hinting including runtime type checking (#46)
- Fixed prepare_for_cellxgene color issue (#145, #146)
- Add CI/CD container build pipeline for testing (#135)
- Fixed example for gene_expression_heatmap and smaller bugfixes related to marker genes (#124)
- Removed pl.group_heatmap as it is fully covered by pl.gene_expression_heatmap
- Removed 'sinto' as dependency and added code in 'create_fragment_file' to create fragment file internally (solves #147)
- The function 'create_fragment_file' was moved to bam tools.
- Added "n_genes" parameter to tools.marker_genes.get_rank_genes_tables, and set the default to 200 (#153)
- Fixed CI/CD build job rules. Only trigger build job when files changed or triggered manually
- Add parameter to plot_pca_correlation to plot correlation with UMAP components (#157)
- Handle NaN values for plot_pca_correlation (#156)
- implemented prepare_for_cellxgene
- Added pl.embedding.plot_embedding() function to plot embeddings with different styles, e.g. hexbin and density (#149)
- Modified pl.embedding.plot_embedding() to plot different embedding dimensions
- Deprecated pl.umap_pub as this is now covered by pl.plot_embedding
- changed typing to beartype.typing
- Added GenomeTracks plotting
- Fix batch evaluation for small datasets (#148)
- Added \*\*kwargs to functions which are wrappers for other functions
- added RAGI cluster validation to clustering.py (!201)
- started disintegrating fld scoring (!201)
- reorganised ATAC-notebooks (!201)

### Changes to notebooks
- Added prepare for cellxgene notebook (#139)
- Added plot of highly expressed genes to RNA notebook 03 (#43)
- Changed structure of notebooks in directory; added "notebooks" subdirectories for RNA and ATAC

## 0.2 (30-08-2023)
- fix error in prepare_for_cellxgene caused by .uns[_color] not matching .obs column. (#176)
- implemented prepare_for_cellxgene (#147)
- fixed raw value copy issue in rna/02-batch notebook
- Added parameters for the TOBIAS flags in the config file to write_TOBIAS_config()
- Added logging verbose and decorator to ATAC related functions
- Fix "shell not found" error for CI pipeline (#129)
- Pinned scikit-learn to version <=1.2.2 (#128)
- Added script for gene correlation and comparison between two conditions
- Added check for marker gene lists (#103)
- Keep notebook metadata on push to prevent deleting kernel information
- Added sctoolbox as default kernel to RNA & ATAC notebooks
- Added check of column validity to tools.marker_genes.run_DESeq2() (#134)
- Increase test coverage for plotting functions (#126)
- Apply fixes to bugs found by increasing the test coverage.
- Added type hinting to functions.
- Revised doc-strings.
- run_rank_genes() auto converts groupby column to type 'category' (#137)
- Fix parameter for gene/cell filtering (#136)
- Add Check to _filter_object() if column contains only boolean (#110)
- Add support of matrx and numpy.ndarray type of adata.X for predict_sex (#111)
- Add method to get pd.DataFrame columns with list of regex (#90)
- Added 'pairwise_scatter' method for plotting QC metrics (#54)
- Add ATAC quality metrics TSSe (ENCODE), FRiP
- Revised FLD density plotting
- Adjusted style of default values in docs (#33)
- Added 'plot_pca_correlation' for plotting PCA correlation with obs/var columns (#118)
- Removed outdated normalization methods.
- Changed all line endings to LF (#138)
- Disabled threads parameter for tSNE (#130)
- Added 'plot_starsolo_quality' and 'plot_starsolo_UMI' to plotting module (#78)
- Fixed issues with clustered dotplot with new code (#122)

### Changes to RNA notebooks
- Added display of 3D UMAP html in notebook 04 (#119)

### Changes to ATAC notebooks
- Fixed assembling atac notebook 01
- Fixed get_atac_thresholds_wrapper and renamed it to get_thresholds_wrapper
- Added custom cwt implementation
- Added additional parameters to add_insertsize_metrics
- Revised nucleosomal score scoring

## 0.1.1 (24-05-2023)
- Fixed import issue
- Make version accessible
- Added check for CHANGES.rst in gitlab-ci
- Pinned numba==0.57.0rc1 due to import error (#117)
- Fixed bug in tools.norm_correct.atac_norm
- Added check for sctoolbox/_version.py file in gitlab-ci

## 0.1 (22-05-2023)
- First version
