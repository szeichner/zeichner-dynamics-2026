# Monomeric and polymeric plant carbohydrates drive distinct population and metabolic dynamics in a soil microbial community

Sarah S. Zeichner, Xinyu Chen, Katerina Estera-Molina, G. Michael Allen, Jessica R. Wollard, Jeffrey A. Kimbrel, Steven J. Blazewicz, Ludmilla Aristilde, Patrick M. Shih, and Jennifer Pett-Ridge

## Release files

The manuscript cites archive DOI 10.5281/zenodo.24294247. The workbook in `tables/` uses the manuscript and supplement numbering. Table S4 is a separate gzip-compressed TSV. The workbook index and the crosswalk below identify the supporting source for each item.

The five final main figures and 21 supplementary figures are stored as PNGs in `figures/main/` and `figures/supplementary/`. These are the actual embedded manuscript and supplement images. Analysis and panel-generation scripts are retained in `scripts/`. Some use project-relative or historical working paths and generate intermediate panels. The numbered PNGs include the final assembled panels and artwork. Figure 5 uses the fraction of carbon atoms labeled in data/derived/metabolite_fractional_labeling.tsv. Run scripts/figures/generate_figure5_multiomics_v10_logx.py to rebuild it. Figure S20 uses within-sample averages for the five TCA intermediates in Table S10. Run scripts/figures/generate_figureS20.py to rebuild it. The aggregate rate-ratio bootstrap resamples these five measurements together within each biological sample at each harvest (scripts/analysis/compute_normalized_bootstrap_GX_ratios.py).

## Study labels and inclusion

GLUCOSE and XYLOSE identify which of the co-supplied monomers carried the tracer. CELLULOSE and HEMICELLULOSE identify the same polymer treatment in historical data and manuscript labels. Basal and unamended control labels are retained as recorded. P1, P2 and P3 denote early monomer response, late monomer succession and hemicellulose-associated expression, respectively.

There were 79 sequenced metatranscriptome libraries and 74 libraries in the KO ordination. S1 identifies inclusion per library and documents missing measurements. S2 reports the dose per 17.2 g assumed dry soil. S19 and S20 report 16S and ITS ASV-level EAF estimates. Files named phylum_EAF_bootstrap_CIs.tsv and phylum_weighted_EAF_bootstrap_CIs.tsv contain phylum-level results. Table S14 correlates individual KO trajectories with the fraction of molecules labeled (1 − f₀) for the ten Figure 4 metabolites and O-acetylserine. Individual coefficients are in data/derived/program_metabolite_perKO_distributions.tsv. SD7 and Figure S21 report 85 program, tracer and metabolite comparisons with exact permutation probabilities. NAA denotes five-carbon N-acetyl-alanine. Table S10 gives both the fraction of carbon atoms labeled (sum of isotopologue index times fraction divided by carbon count) and the fraction of molecules carrying any label (1 minus M+0). Table S10 includes all measured isotopologues for the ten Figure 4 metabolites, with blank fractions for failed measurements. NAA and pyruvate have no hemicellulose isotopologue series. Source timepoints and nominal figure timepoints are both provided. The per-KO S14 results exclude N-acetylglutamate. Original instrument exports and historical broader correlation analyses retain their original analyte sets. SD4 reports an interaction F test; the source filename retains the historical term lrt.

## Supplementary tables and data

| Workbook tab or separate item | Contents | Archive source |
|---|---|---|
| S1_sample_metadata | Per-sample metatranscriptome quality-control metrics | tables/TableS1_sample_metadata_QC.tsv |
| S2_soil_amendment | Substrate amendment details | tables/TableS2_soil_amendment_summary.tsv |
| S3_NMDS_coordinates | NMDS coordinates | tables/TableS3_NMDS_coordinates.tsv |
| S4 (separate file) | DESeq2 full results | tables/TableS4_DESeq2_full_results.tsv.gz |
| S5_pathway_CAZy_DESeq2 | Pathway and CAZy aggregated DESeq2 results | tables/TableS5_pathway_CAZy_aggregated_DESeq2.tsv |
| S6_CAZy_broad_group | CAZy broad group DESeq2 results | tables/TableS6_CAZy_broad_group_DESeq2.tsv |
| S7_CAZy_family_DESeq2 | CAZy family-level DESeq2 results | tables/TableS7_CAZy_family_DESeq2.tsv |
| S8_program_assignments_k3 | k = 3 program assignments | data/derived/kmeans_program_assignments.tsv |
| S9_subcategory_assignments | Program subcategory keyword assignments | tables/TableS9_program_subcategory_assignments.tsv |
| S10_isotopologue_fractions | Metabolomics isotopologue fractions | tables/TableS10_isotopologue_fractions.tsv |
| S11_GX_bootstrap_ratios | Glucose-to-xylose (G/X) bootstrap rate ratios | tables/TableS11_GX_bootstrap_rate_ratios.tsv |
| S12_pairwise_DE_summary | Pairwise differential abundance summary | tables/TableS12_pairwise_DE_summary.tsv |
| S13_bulk_13C_recovery | Bulk ¹³C recovery by EA-IRMS | tables/TableS13_bulk_13C_recovery.tsv |
| S14_KO_corr_summary | Summary of per-KO program–metabolite correlations | data/derived/program_metabolite_perKO_summary.tsv |
| S15_pentose_hexose | Transcript abundance of hexose and pentose catabolic routes, supporting the main-text statement that transcripts for both routes were expressed. | tables/TableS15_pentose_hexose_catabolic_investment.tsv |
| S16_program_assignments_k5 | k = 5 program assignments | data/derived/kmeans_program_assignments_k5.tsv |
| S17_bench_notes | Bench notes and wet laboratory metadata | tables/TableS17_bench_notes.tsv |
| S18_LC_gradient | Liquid chromatography gradient program for exometabolite analysis | Workbook only |
| S19_per_taxon_EAF_16S | Per-taxon excess atom fraction, bacteria and archaea | data/qSIP/output/qsip_per_treatment_timepoint_EAF.tsv |
| S20_per_taxon_EAF_ITS | Per-taxon excess atom fraction, fungi | data/qSIP/output/qsip_per_treatment_timepoint_EAF.tsv |
| SD1_BCPCoA_coords | Bray–Curtis PCoA coordinates | data/derived/bc_pcoa_coords.tsv |
| SD2_BCPCoA_eigenvalues | Bray–Curtis PCoA eigenvalues | data/derived/bc_pcoa_eigenvalues.tsv |
| SD3_BC_dist_from_baseline | Bray–Curtis distance from baseline | data/derived/bc_distance_from_baseline.tsv |
| SD4_spline_F_test | Spline interaction F-test results | data/derived/spline_lrt_results_R.tsv |
| SD5_kmeans_k_selection | K-means k-selection metrics | data/derived/kmeans_k_selection.tsv |
| SD6_domain_classification | KO domains and five-program cluster assignments (mnemonic_k5) | data/derived/ko_domain_classification.tsv |
| SD7_prog_metab_spearman | Program–metabolite Spearman correlations | tables/program_metabolite_exact_spearman_full.csv |
| SD8_PERMANOVA_per_timepoint | PERMANOVA per timepoint | data/derived/permanova_per_timepoint.tsv |
| SD9_PERMANOVA_all_pairwise | All 171 pairwise PERMANOVA comparisons | data/derived/permanova_all_pairwise.tsv |
| SD10_centroid_distances | Centroid distances | data/derived/centroid_distances_over_time.tsv |

## Data and code

The data directory contains sequencing metadata, qSIP inputs and outputs, metabolomics, respiration, bulk-soil measurements, and intermediate analyses. Two compressed qSIP outputs are in data/qSIP/output. The additional Zenodo deposit file qsip_16S_growth_results.tsv.gz is distributed separately from the Git checkout. Its SHA-256 digest is recorded in zenodo_extra_files.sha256. From the folder containing the separately downloaded file, verify it with shasum -a 256 -c /path/to/checkout/zenodo_extra_files.sha256. Raw sequence resources and software citations are identified in the manuscript. Historical analysis scripts and environments are provided for provenance. Figure S8 and Table S3 were recomputed together from the archived 74-library Bray–Curtis distance matrix. The two-dimensional nonmetric SMACOF fit used 10 starts, random seed 42, and normalized stress-1 (0.131853). Figure S1 was regenerated from S1, and Figure S21 from the exact-test source of SD7. The wider analysis pipeline was not rerun.

The published workbook and S4 are identical to the copies in the submission package. Derived analysis files with distinct methods or groupings are retained separately. The file subcategory_assignments_alternative.tsv is an alternative classification and is not the source of Table S9.

Run `python scripts/analysis/supplementary_statistical_tests.py` to regenerate `tables/supplementary_statistical_tests_report.tsv` from this checkout. Row A1 pairs each signed 16S ASV EAF with its pooled 72-hour glucose read count. Its percentile interval and lower-tail fraction describe variation across 2,000 ASV resamples (seed 42). Rows D1–D3 use the exact two-sided and across-test Benjamini–Hochberg probabilities from SD7.

## License

See LICENSE for the code and data terms.
