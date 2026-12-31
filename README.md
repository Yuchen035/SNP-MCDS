# Spiking Neural Membrane Systems with Multiple Channels and Synaptic Delays

Zhen Yang and Yufei Chen (equal contribution), Qi Wang, and Yuzhen Zhao (corresponding author)

**Reproduction package v12** · [Supplementary material (PDF, 18 pages)](Supplementary/SNP-MCDS_Supplement_v12.pdf) · [Setup guide](SNP-MCDS/REVIEWER_SETUP.md) · [Reproduction index](SNP-MCDS/RESULTS.md)

This repository contains the register-machine constructions and the Python implementation of the SNP-MCDS anomaly monitoring model. The experiments compare the model with eight other methods on IMS, GRM and CMHS.

## Find a result

| In the paper or supplement | Files |
| --- | --- |
| Universal construction and verification examples (Tables A1–A6) | [Rules, connections and verification script](SNP-MCDS/theory/) |
| Anomaly monitoring model (Figure 10) | [Python implementation](SNP-MCDS/src/optimized.py) and [stepwise checks](Results/network/audit.csv) |
| Classification results (Table 7) | [Nine-method comparison](Results/main/nine_methods.csv) and [fold-level results](Results/main/folds.csv) |
| IMS warning continuity (Figure 11) | [Plot](Results/main/Figure11.svg) and [record-level decisions](Results/main/IMS2_F1_records.csv) |
| Sensitivity, perturbations and ablations (Tables A12–A15) | [Sensitivity](Results/sensitivity/summary.csv), [input perturbations](Results/perturb/summary.csv), [ablations](Results/ablation/summary.csv) and [delay tests](Results/cost/extra.json) |
| Runtime and peak incremental memory (Tables A17–A18) | [Matched-input comparisons](Results/cost/extra.json), [nine-method benchmark](Results/cost/summary.csv) and [measurement details](Results/README.md) |

See the [reproduction index](SNP-MCDS/RESULTS.md) for the source files, outputs and counting conventions for each table. The [supplement](Supplementary/SNP-MCDS_Supplement_v12.pdf) uses the figure and equation numbers of the article.

## Run the code

The tested environment is 64-bit CPython 3.14.3 with NumPy 2.4.4 on Windows 11. From the repository root, run these commands in PowerShell. The theory checks do not require any sensor data.

```powershell
cd SNP-MCDS
py -3.14 -m venv ..\review-env
$reviewPython = (Resolve-Path ..\review-env\Scripts\python.exe).Path
& $reviewPython -m pip install -r requirements.txt
& $reviewPython -m pip check
& $reviewPython -X utf8 reproduce.py theory
```

Raw signals are not redistributed. Follow [Section 2 of the setup guide](SNP-MCDS/REVIEWER_SETUP.md#2-locate-the-exact-signals) to prepare the original [IMS](https://data.nasa.gov/dataset/ims-bearings), [GRM](https://doi.org/10.5281/zenodo.14388093) and [CMHS](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) files in `raw/`. Then run in the same PowerShell session:

```powershell
& $reviewPython -X utf8 preflight.py --raw raw
& $reviewPython -X utf8 reproduce.py all --raw raw --workers 4
```

Allow roughly 40 minutes on a machine similar to the test system once the environment and data are ready. The repeated CPU benchmarks account for most of that time. Use `--workers 1` if memory is limited. The nine-method benchmark runs sequentially regardless of the worker count. Do not use `-O` or `-OO`: verification relies on Python assertions.

## Verify a run

Each run creates a timestamped folder under `SNP-MCDS/results/`. Check `verification.json` there for `"status": "PASS"`. The verifier checks the numerical results and network outputs across 135,136 monitored records. The [recorded results](Results/) are separate from new runs. They include the measurements reported in the supplement; timings, memory peaks and their rankings can vary across runs.

![Figure 11. Warning performance on the IMS dataset](Results/main/Figure11.svg)
