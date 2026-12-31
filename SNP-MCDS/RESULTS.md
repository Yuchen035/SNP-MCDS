# Reproduction index

Source paths are relative to the directory containing `reproduce.py`. Output paths refer to one run or to the archived Results directory. The archives exclude raw signals and intermediate caches. In the combined bundle, recorded outputs are in `../Results/` relative to this file.

Run `python -X utf8 reproduce.py all --raw raw --workers 4` after [setup](REVIEWER_SETUP.md). Stages below also identify the commands for a staged run. Run `main` first, then pass its output directory as `--run RUN_PATH` to `studies`, `cost` and `verify`, in that order. The `theory` stage runs independently.

## Article

| Item | Stage | Source or output |
| --- | --- | --- |
| Tables 1–4, Figs. 2–9 | theory and analytical counts | See supplementary Tables A1–A6 below. Literature comparisons are analytical, not software benchmarks. |
| Figure 10 and Table 5 | main, studies | `src/optimized.py` (shared rules and compact edges), `src/network.py` (readout), `ablation/full_4.json`, `ablation/full_14.json` and `ablation/resources.csv`. The exported edge count includes the output to the environment but not external input connections. |
| Table 6 and Eqs. (6.1)–(6.3) | main | `src/extract.py`, `src/dataflow.py`, `src/metrics.py`, `src/estimators.py` and `src/compare.py`. Only SNP-MCDS quantizes the normalized inputs. |
| Table 7 | main | `main/nine_methods.csv` and `main/folds.csv`. Confusion counts are pooled; ROC-AUC and AP are means across folds. Rankings use values before display rounding. |
| Figure 11 and Eq. (6.4) | main, studies | `main/IMS_episodes.csv`, `main/IMS2_F1_records.csv`, `main/ims.csv` and `main/Figure11.svg`. The latter three are produced in the studies stage. The archived name `Figure10.svg` points to the same plot via an identical copy. |

## Supplementary material

| Table | Reproduction path and interpretation |
| --- | --- |
| A1 | Local rules and applicability conditions: `theory/rules.csv` and `theory/verify.py`. |
| A2 | Instruction labels, nodes and directed connections: `theory/program.csv`, `theory/nodes.csv`, `theory/edges.csv`. |
| A3 | Group the rules and edges by neuron or role using the preceding files. Compare the counts with `theory/verification.txt`. |
| A4 | Compare the two output times in each trace printed by `theory/verify.py`. The first input block arrives at step end 0 in each run. |
| A5 | The same checks cover merged instructions, separate instructions and merged instructions with relays. Follow the construction names or sizes, not the order of the rows. |
| A6 | Count resources in Figs. 2–6, 8 and 9 using the conventions in supplement Sec. 3. This is a manual module comparison, not a generated CSV. |
| A7 | `main/splits.csv` (main), `main/A7.csv` (studies) and `main/*_split.json`. Normal and abnormal counts are evaluated records only. |
| A8 | IMS positions 545–550 in `main/IMS2_F1_records.csv`: k, cumulative, received, step and B1-G_warning. |
| A9 | Multiply the quantile field of `main/thresholds.csv` by 100 for each GRM and CMHS fold. IMS uses the 99th percentile of 50 validation scores for the eight comparison methods. |
| A10 | `src/optimized.py` and `network/test27.csv`: all 27 triples of intensities, three records per triple. Only OUT sends warnings to the environment. |
| A11 | TN, FP, FN, TP and the false and hit columns of `main/nine_methods.csv`. The latter two count flagged files or cycles, not records. See also `main/CMHS_all.csv` for the separate all-cycle evaluation. |
| A12(a,b) | `sensitivity/summary.csv` and `sensitivity/experiments.csv`; axes gamma, Q, K and T. The fit and bands axes cover training size and the GRM band study. IMS training-size comparisons use 247 common evaluation records only. |
| A13 | `perturb/summary.csv`: filter scope=paired and read eligible_last and new_last for each sigma and direction. A zero denominator means no eligible pairs. |
| A14(a,b) | `ablation/summary.csv`, `ablation/resources.csv` and `ablation/training_codes.csv`. Use miss_edge_spikes for the count per outgoing MISS synapse, not transmitted. See case labels below. |
| A15 | `cost/extra.json` under delay: rows remove the direct delay, the three cumulative delays or all four. Entries count changed scores, changed warning decisions and off-schedule warnings. For relay substitution see variant relay in `ablation/summary.csv` and `ablation/resources.csv`. |
| A16 | `network/*_network.csv` and `network/audit.csv`: sum records, OUT_warnings and differences by dataset. Read MISS at input + 2 and the environment at input + 7. |
| A17(a,b) | `cost/extra.json`, keys full and triple. Each uses 0 for the set implementation and 1 for explicit simulation. Read median (ms) and peak (MiB). See `main/triple.csv` for the alternative criterion's classification results. |
| A18 | `cost/system.json`, `cost/trials.csv`, `cost/rounds.csv`, `cost/summary.csv`. See `src/benchmark.py` and `src/report.py`. For the source hashes recorded at measurement time, see the [benchmark source note](../Results/README.md#benchmark-source). The independent A17 comparison uses a different implementation and timing boundary. |

## Boundary checks

For B1 (Table A14, case 2), the last two records of a sequence can contribute enough intensity for a spike one step after the last scheduled output. This happens when their capped intensities sum to at least three. The simulator checks the exact positions of these pulses, including the last sequence of each fold. See extra_blank in ablation/ablate_folds.csv and ablation/summary.csv. A spike at such a step has no associated record and is not classified as a false positive. In the full model, OUT forgets the lone cumulative spike at that step.

## Identifiers and checks

IMS2, USP and UCI14 are internal identifiers for IMS, GRM and CMHS. B1-G denotes the full SNP-MCDS model. Load the per-fold `main/*_predictions.npz` arrays with `allow_pickle=False`.

Table A14(a) cases 1–6 are full, B1, current, union, binary and uncapped, respectively. In B1 only, the direct path is removed and OUT forwards a single spike from COINCIDENCE. The extra_blank field counts outputs outside scheduled record positions; these do not enter record-level classification. They are distinct from the delay tests in A15. The additional any variant is a diagnostic control, not a tenth method.

The IMS split is 98 training, 50 validation and 836 monitored records. Only the two reference intervals (296 records) enter the classification metrics. GRM uses five file-level folds (2,000 windows); CMHS uses four valve-condition folds (132,300 seconds; stable cycles for the main evaluation). Diagnostic CSV export groups contain at most 7,200 rows. They do not restart training or split a test fold. Scores and alerts are checked on all 135,136 monitored records. The six metrics have six outright firsts, ten tied firsts and two thirds across the three datasets, using unrounded scores.

A17 starts with quantized codes. The explicit-event model and a direct implementation use the same rule and return results and final memory. The peak field is in MiB. A18 instead starts with normalized features. It includes model-specific encoding, construction, training, threshold calibration where applicable, detection and output. It excludes raw data loading, common feature preparation, evaluation and verification. Each method processes at most 32 detection records per block. The table reports median total milliseconds across seven shuffled rounds after warm-up, summing folds first. Peak incremental memory is the largest per-fold tracemalloc peak in KiB from a separate pass. This is not process RSS. Execution times, memory and rankings based on them may vary. The numerical verification checks outputs, not equality of benchmark times.

For a complete run, `verification.json` records the numerical checks. The code manifest covers the distributed source files; the hashes in the recorded cost log serve a different purpose. Do not overwrite the archived logs when repeating the benchmarks.
