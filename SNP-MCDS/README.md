# Spiking Neural Membrane Systems with Multiple Channels and Synaptic Delays

Zhen Yang and Yufei Chen (equal contribution), Qi Wang, and Yuzhen Zhao (corresponding author)

Run `python -X utf8 reproduce.py theory` to check the universal system for function computation and its variants without downloading sensor signals. See [the reproduction index](RESULTS.md) for the link between the source files and the paper.

The Figure 10 model and all eight comparison methods run in Python. The neural model represents spike counts, firing and forgetting rules, channel selection and delayed synapses explicitly. It is not trained by fitting a classifier to the test labels.

- [Installation and raw signals](REVIEWER_SETUP.md)
- [Output files and measurement protocol](RESULTS.md)
- [中文操作说明](使用说明.md)

Use 64-bit CPython 3.14 and the pinned NumPy version. From the extracted folder, after installing the requirements and placing the raw signals:

    python -X utf8 preflight.py --raw raw
    python -X utf8 reproduce.py all --raw raw --workers 4

The command checks the register machine construction, verifies the signals, rebuilds the features and runs the nine methods, the controlled studies, the resource measurements and the numerical checks. It creates a new directory under results. Do not use -O or -OO: assertions are part of the checks.

## Figure 10 in the source

1. src/dataflow.py standardizes each component using normal training data. For each sensor it takes the maximum absolute standardized component, then applies arctangent normalization. There is one component for IMS and CMHS and eight for GRM. The network supports five codes (Q = 5). With the absolute deviations and arctangent normalization used here (gamma = 2.5), the main experiments use only codes 3, 4 and 5, corresponding to 6, 8 and 10 data spikes. The separate 11-spike signal switches each input neuron from training to detection.
2. src/optimized.py defines shared_rules, compact_edges and simulate. Each neuron keeps its own state. MISS counts channels with an unseen code and forwards intensity 0, 1 or 2. The SHIFT paths align three consecutive intensities at COINCIDENCE. Its output and the current intensity arrive together at OUT. An alert requires a current intensity of 2, or an intensity of 1 with a three-record sum of at least 3.
3. src/network.py checks all 27 intensity triples and reads the actual model state for scoring. For input step t, MISS at the end of t+2 gives the anomaly score. OUT receives the combined input at the end of t+6. The environment receives only the alert at t+7, not the score.
4. src/compare.py evaluates the scores and alerts and runs the eight baselines. The direct membership calculation checks the same decision rule; it is neither the source of the reported network predictions nor a tenth method in the rankings.
5. src/benchmark.py uses the same simulate function without diagnostic logging. It retains one alert byte per record. Timing and memory are measured separately. In v12, the simulator reuses two lists of active neuron IDs and stores each transmission as adjacent target and spike-count entries in an arrival queue. Multiple arrivals are summed before a neuron next selects a rule.

### Sequence boundaries and IMS calibration

The last scheduled warning is read seven steps after the last input. The simulation then continues while any neuron needs to process an arrival or a synaptic delivery remains pending. This does not introduce new records, clear learned codes or extend the output window. Figure 10 uses three empty steps between sequences; these are distinct from the final drain.

The eight comparison methods fit on IMS records 1–98 and calibrate their thresholds from records 99–148 only. Neither the classification nor the timing path computes an unused training-score vector for IMS calibration. GRM and CMHS retain their training quantiles and validation criteria. No validation record is used to train the SNP-MCDS model.

## Figure 11 and worker limits

The studies stage generates the English IMS plot from the individual warning records. To redraw it from a copy of a completed run, use `python -X utf8 src/figure11.py RUN_PATH/main`. This writes Figure11.svg and the identical legacy alias Figure10.svg in that directory. The latter name is retained solely for the file reference on page 18 of the supplement.

The workers option limits the sensitivity and perturbation process pools; the perturbation pool uses at most three workers. The nine-method benchmark remains sequential.

Raw signals are not distributed. Use the original providers' access and license terms. Reference outputs under checks are for verification, not prediction.
