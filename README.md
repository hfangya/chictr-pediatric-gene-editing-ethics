# ChiCTR registry reanalysis V3.1

This repository reproduces the ChiCTR analysis reported in the revised manuscript. The code, notebook and selected reference tables live here. The OSF companion package contains the query-level and record-level inputs, reviewer decisions, complete reference outputs, code snapshot and figures.

- [GitHub repository](https://github.com/hfangya/chictr-pediatric-gene-editing-ethics)
- [OSF companion project](https://osf.io/vp6ny/)

## Search and screening

The original search took place on **2026-08-11**. The revalidation search took place on **2026-11-18**. The inclusive registration eligibility window was **2018-03-01 to 2026-07-31**.

| Search term | Query-level hits |
|---|---:|
| gene therapy | 12 |
| gene editing | 1 |
| base editing | 0 |
| AAV | 14 |
| CRISPR | 17 |
| 基因治疗 | 21 |
| 基因编辑 | 4 |
| 碱基编辑 | 0 |

Two reviewers independently screened 45 unique registry records after normalizing registration IDs across queries. They agreed on 42 initial decisions and resolved three disagreements by consensus. The screened input retains the initial decisions, final adjudication and exclusion reasons. The strict direct in vivo cohort contains 13 records. The eligibility, DSMB pending-status and time-grouping sensitivity analyses are included in the full reference outputs. Earlier and Later periods are descriptive registration-date groups separated at 2023-03-01.

## Reproduce the results

Use Python 3.13.9 and the pinned dependencies. Extract the V3.1 OSF tree into a sibling folder called `osf_data`. Run these commands from the repository root. The three required inputs are in `osf_data/data/`.

```console
python -m pip install -r requirements_v3_1.txt
python -B run_chictr_reanalysis_v3_1.py --data-dir ../osf_data/data --output-dir clean_run
python -B run_chictr_reanalysis_v3_1.py --data-dir ../osf_data/data --output-dir clean_run --overwrite-generated
python -B verify_release.py --reference-dir ../osf_data/reference --output-dir clean_run
```

The second run generates the repeat-run hash audit. The verifier compares analytical outputs with the frozen reference and checks the revised manuscript values. The OSF `reference/` folder is the archived reference. The local `clean_run/` folder holds generated results.

For interactive use, place the OSF `data/` folder in the repository root and use **Restart Kernel and Run All** in the notebook. For command-line execution in a fresh kernel, run:

```console
python -B run_chictr_reanalysis_v3_1.py --execute-notebook --data-dir ../osf_data/data --output-dir notebook_run
```

The standard run uses the frozen source HTML inventory. Supply `--html-dir` for an optional source-byte audit or `--history-root` for an optional audit against available historical analysis exports. The OSF reference includes the author-side screening verification and the three figures in PNG and TIFF.

## Expected results

| Measure | Earlier | Later |
|---|---:|---:|
| Strict cohort | 6 | 7 |
| Prospective registration | 5/6 | 7/7 |
| Median approval-to-registration interval, days | 67 | 17 |
| IPD sharing commitment marked Yes | 3/6 | 1/7 |
| DSMB clearly reported present | 5/6 | 2/7 |

The 69 query-level hits correspond to 45 unique records, with 32 exclusions and 13 strict inclusions. The Later DSMB sensitivity range is 2/7 to 5/7. Three exploratory Fisher exact tests give p-values of 0.462, 0.266 and 0.103 respectively for prospective registration, IPD sharing commitment and clearly reported DSMB presence. The interval analysis has 13 observations. The Mann–Whitney U decision rule requires at least 30.
