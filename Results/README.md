# Recorded results and verification

For the reproduction index, open `SNP-MCDS/RESULTS.md` in the combined distribution or the source ZIP. Raw signals, feature caches and temporary study arrays are not included. Do not use this directory as the output of a new run.

- `main/` holds the ten splits, calibration thresholds, nine-method results and per-record predictions. Load the NPZ files with `allow_pickle=False`. [Figure 11](main/Figure11.svg) is drawn from [836 IMS records](main/IMS2_F1_records.csv) and [the timeline summary](main/ims.csv). Figure10.svg is a byte-identical alias for the historical filename in the supplement, not the network diagram.
- `network/` contains stepwise readouts. Export batches are not separate fits. `ablation/`, `sensitivity/` and `perturb/` contain the controlled studies. These outputs were regenerated from the original signals using the distributed source.
- `cost/extra.json` preserves the recorded delay tests and matched-input comparisons in Tables A15 and A17. These use a separate explicit-event implementation and start from quantized inputs. Their times and MiB measurements are not part of Table A18.
- `cost/system.json`, `cost/trials.csv`, `cost/rounds.csv` and `cost/summary.csv` are the v12 measurements reported in Table A18. Each method starts from normalized features, retains warning flags and uses at most 32 detection records per block. Median total time is reported in ms. Peak incremental allocations are in KiB, not process RSS.

`verification.json` reports the numerical checks from an independent raw-signal run. It does not certify that timings or memory peaks will repeat. The archived costs above correspond to the reported measurements, not the independent rerun. Runtime, peak allocations and their ranks can vary. Verification requires correct decisions, numerical results and complete, valid measurement logs rather than identical performance numbers.

`SHA256SUMS` covers the files in this results directory except the manifest itself. Verify it relative to this directory.

## Benchmark source

The five source hashes in `cost/system.json` match the [v12 files used for Table A18](https://github.com/Yuchen035/SNP-MCDS/tree/55efae1a83f6f50b596397b0d73b264366ce8cc8/SNP-MCDS/src). Of those files, only `dataflow.py` and `estimators.py` have changed since the measurement, and only by the addition of English comments. To verify the current code, run `sha256sum -c SHA256SUMS` from the `SNP-MCDS/` subdirectory.
