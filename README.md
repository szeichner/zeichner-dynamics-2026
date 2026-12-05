# Monomeric and polymeric plant carbohydrates drive distinct population and metabolic dynamics in a soil microbial community

Sarah S. Zeichner, Xinyu Chen, Katerina Estera-Molina, G. Michael Allen, Jessica R. Wollard, Jeffrey A. Kimbrel, Steven J. Blazewicz, Ludmilla Aristilde, Patrick M. Shih, and Jennifer Pett-Ridge

Data, analysis code, figures, and supplementary tables accompanying the manuscript. [Zenodo archive](https://doi.org/10.5281/zenodo.24294247)

## Repository contents

| Location | Contents |
|---|---|
| `data/` | Sequencing metadata, qSIP data, metabolomics, respiration, bulk-soil measurements, and derived results |
| `figures/main/` | Figures 1–5 as they appear in the manuscript |
| `figures/supplementary/` | Figures S1–S21 as they appear in the supplement |
| `tables/` | Supplementary workbook, source tables, and statistical test report |
| `scripts/` | Analysis and figure-generation code |
| `environment/` | Software environment specifications |

The [supplementary workbook](tables/Zeichner_et_al_supplementary_tables.xlsx) contains Tables S1–S3 and S5–S20 and Supplementary Data SD1–SD10. Its index lists the source for each item. [Table S4](tables/TableS4_DESeq2_full_results.tsv.gz) contains the full DESeq2 results as a compressed TSV.

The 16S qSIP growth results (`qsip_16S_growth_results.tsv.gz`) are distributed separately through Zenodo. To verify the download, run `shasum -a 256 -c /path/to/checkout/zenodo_extra_files.sha256` from the directory containing the file.

## Interpreting the data

- **Treatments.** Glucose and xylose were added together. `GLUCOSE` and `XYLOSE` identify which sugar carried the ¹³C tracer. `CELLULOSE` in the source data corresponds to the hemicellulose treatment in the manuscript.
- **Sequencing.** Table S1 documents sample inclusion and missing measurements. Of 79 sequenced metatranscriptome libraries, 74 were included in the KEGG Orthology (KO) ordination.
- **Transcriptional programs.** P1 denotes the early monomer response, P2 the later monomer succession, and P3 hemicellulose-associated expression.
- **Metabolite labeling.** Table S10 reports the fraction of carbon atoms labeled, $\sum_i i f_i / n_C$, and the fraction of molecules carrying any label, $1 - f_0$, for the ten Figure 4 metabolites. Figure 5 uses the first measure and Table S14 uses the second. NAA denotes five-carbon N-acetyl-alanine. NAA and pyruvate have isotopologue measurements for the monomer treatments only. Blank fractions indicate unavailable measurements.
- **qSIP.** Tables S19 and S20 report excess atom fraction (EAF) for individual 16S and ITS amplicon sequence variants, respectively. Phylum-level estimates are in `phylum_EAF_bootstrap_CIs.tsv` and `phylum_weighted_EAF_bootstrap_CIs.tsv`.

## Reproducing selected results

| Result | Source or script |
|---|---|
| Figure 5 | [`generate_figure5_multiomics_v10_logx.py`](scripts/figures/generate_figure5_multiomics_v10_logx.py) uses [fractional ¹³C labeling](data/derived/metabolite_fractional_labeling.tsv). |
| Figure S8 and Table S3 | Both use the same two-dimensional NMDS fit to the 74-library Bray–Curtis distance matrix (10 starts, seed 42, normalized stress-1 = 0.131853). |
| Figure S10 | [SD9](data/derived/permanova_all_pairwise.tsv) contains all 171 pairwise PERMANOVA comparisons among treatment–timepoint groups. |
| Figure S20 | [`generate_figureS20.py`](scripts/figures/generate_figureS20.py) averages five TCA-cycle intermediates within each sample. The [rate-ratio bootstrap](scripts/analysis/compute_normalized_bootstrap_GX_ratios.py) resamples those measurements together. |
| Figure S21 | [SD7](tables/program_metabolite_exact_spearman_full.csv) contains the 85 program–metabolite correlations and their exact permutation probabilities. |

To regenerate the [supplementary statistical test report](tables/supplementary_statistical_tests_report.tsv), run the following from the repository root.

```sh
python scripts/analysis/supplementary_statistical_tests.py
```

Some historical scripts use paths from the original analysis or produce individual figure panels. The `figures/` directories contain the assembled figures. The full analysis pipeline was not rerun for this release.

## License

See [LICENSE](LICENSE) for code and data terms.
