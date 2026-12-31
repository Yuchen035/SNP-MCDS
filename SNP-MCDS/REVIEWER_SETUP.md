# SNP-MCDS: clean-room setup notes

Run from the extracted SNP-MCDS directory. The commands below use Windows PowerShell. For a standalone release ZIP, check its SHA-256 against the supplied checksum before extraction. A GitHub-generated source ZIP has a different hash; run `preflight.py --raw raw` inside the directory containing `SHA256SUMS`.

## 1. Check the Python environment

Use 64-bit CPython 3.14 in a writable local directory. Run the following commands one at a time in the same PowerShell session. Choose **one** environment location, then use the shared installation commands below. No activation is needed.

**Standard location** (next to the extracted folder):

    py -3.14 -m venv ..\review-env
    $reviewPython = (Resolve-Path ..\review-env\Scripts\python.exe).Path

**Fallback for redirected or synchronized folders.** If environment creation fails at `ensurepip` or pip cannot rename a file, leave the incomplete environment untouched. Create a fresh environment in a writable local temporary folder instead:

    $reviewEnv = Join-Path ([IO.Path]::GetTempPath()) ("SNP-MCDS-" + [guid]::NewGuid().ToString("N"))
    py -3.14 -m venv $reviewEnv
    $reviewPython = Join-Path $reviewEnv "Scripts\python.exe"

If the temporary folder is also redirected, replace `[IO.Path]::GetTempPath()` with a writable local path. In a new PowerShell session, set $reviewPython again to the full path of the environment's Scripts\python.exe. Temporary environments may be removed by system cleanup.

**Install and check** (both locations):

    & $reviewPython -m pip install -r requirements.txt
    & $reviewPython -m pip check
    & $reviewPython -X utf8 reproduce.py theory

**UTF-8 output.** Keep `-X utf8` before the script name as shown here and in the commands below. If file paths or output look garbled in a Windows console or a redirected stream, set the console encoding for this session before launching Python:

    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

## 2. Locate the exact signals

[IMS original source](https://data.nasa.gov/dataset/ims-bearings) · [NASA PCoE, item 4](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/). Use only the acquisition files of 2nd_test. Data are not redistributed. Check the source and mirror terms before downloading.

**Automatic IMS import.** With curl on PATH, explicitly request the required part of the [public third-party mirror, version 1](https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset). The helper uses HTTPS byte ranges (144,847,811 bytes instead of the full 1.67 GB archive). Allow 1 GB of free space for this step. No credentials are used. Training and preflight never download data.

    & $reviewPython -X utf8 fetch_ims.py --download
    & $reviewPython -X utf8 fetch_ims.py --check

**Offline or fallback import.** If the mirror changes, blocks range requests or is unavailable, use ONE of these commands with the actual full mirror ZIP or an already extracted directory of the 984 timestamped files. For the NASA source, unpack nested archives first.

    & $reviewPython -X utf8 fetch_ims.py --from-path "C:\data\bearing-dataset.zip"
    & $reviewPython -X utf8 fetch_ims.py --from-path "C:\data\2nd_test"

The helper verifies the 984 original files against checks/ims_sha256.csv before placing them directly in raw/2nd_test/ (2004.02.12.10.32.39 through 2004.02.19.06.22.39; 20,480 rows by 4 channels each). Do not normalize line endings. If raw/2nd_test already exists it is checked only, never overwritten. For a different location pass the same --raw directory to all three scripts.

**Remaining inputs for the full run:**
- [GRM](https://doi.org/10.5281/zenodo.14388093): of six files, use Baseline.zip (279,825,671 bytes) and Bearing.zip (277,095,776 bytes), not Bearing+Unbalance.zip. Put the two unchanged ZIPs directly in raw/. The experiment uses 10, 20, 30 and 40 Hz, with 50 baseline files and 50 bearing-fault files at each speed (400 files in total).
- [CMHS (UCI repository)](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems): use the Download button for the 73.1 MiB archive. Rename the downloaded ZIP to hydraulic.zip without re-compressing. Place it in raw/. It contains profile.txt and the sensor files at its root.

    (Get-ChildItem -File raw\2nd_test\2004.*).Count
    Get-FileHash raw\Baseline.zip,raw\Bearing.zip,raw\hydraulic.zip

Compare the GRM and CMHS digests with `checks/usp_sha256.csv` and `checks/uci_sha256.csv`, respectively. The file IDs `IMS2`, `USP` and `UCI14` correspond to IMS, GRM and CMHS.

## 3. Run and verify

    & $reviewPython -X utf8 preflight.py --raw raw
    & $reviewPython -X utf8 reproduce.py all --raw raw --workers 4

This is a local Python workflow. Allow several GB of RAM and free space. Use --workers 1 for limited memory. The sensitivity study uses the requested number of workers. The perturbation study uses the smaller of the requested number and three. Cost measurements run sequentially. For comparable timing, close unrelated workloads. The CPU measurements can take much longer than the classification checks. All stages run offline once the environment and raw signals are available.

To run in stages instead, replace all with main above. Copy the printed output directory into RUN_PATH in the next commands:

    & $reviewPython -X utf8 reproduce.py studies --run "RUN_PATH" --workers 4
    & $reviewPython -X utf8 reproduce.py cost --run "RUN_PATH"
    & $reviewPython -X utf8 reproduce.py verify --run "RUN_PATH"

To check the ten preprocessing splits separately after the main stage, run `& $reviewPython -X utf8 check_preprocessing.py --run "RUN_PATH"`. The feature caches needed for this command are created locally. Do not use the published Results directory as RUN_PATH for a new experiment.

Use a fresh run directory after an interruption. See RESULTS.md for the output map and the difference between performance and computational-cost runs. The verification script checks numerical results and individual outputs. It does not require identical timing or memory on another computer.
