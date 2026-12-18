# Cross-layer spoofing detection under adaptive attackers

Simulation and analysis code for the paper *Cross-Layer Spoofing Detection in
Industrial Wireless IoT under Adaptive Attackers*.

The detector fuses a physical-layer channel state information (CSI) fingerprint
with a process-consistency check on the reported telemetry, and calibrates both
with conformal p-values. The code measures how much an attacker who forges both
layers can get away with: the evasion budget b\*, the CSI accuracy the attacker
needs, how close they must stand to the victim, and what template poisoning does
over time.

Everything here is simulation, plus an analysis of a public ESP32 CSI dataset.
No oilfield or plant data is used or needed.

## Layout

```
sim/            Level-2 simulator: physical attacker with its own radio and antennas
  sim.py        channel, plant and detector library used by the other scripts
  sim2.py       rolling conformal calibration, gated/ungated templates, power cap, knowledge age
  sim3.py       insider, b* frontier, sub-wavelength proximity, walk-away poisoning
  sim3b.py      poisoning with attacker traffic share 0.5-1.0
  exp4.py       b* vs window length, gateway array size, residual autocorrelation
  figs.py       paper figures from the stored JSON
  results/      stored results, one JSON file per script
level1/         Level-1 simulator: feature-level oracle attacker (see level1/README.md)
notebooks/      real-data checks on the Zenodo ESP32 CSI dataset
scripts/        reproduce.sh reruns everything and checks it against results/
```

Running `sim.py` on its own repeats early exploratory runs that are not in the
paper. Its functions are imported by the other scripts.

## Requirements

Python 3.13. The stored results were produced with the pinned versions:

```
pip install -r requirements.txt
```

`jupyter` and `nbformat` are only needed for the notebooks. Other numpy/scipy
versions run fine, but the last digits of the outputs may change.

## Reproducing the results

The stored JSON files are committed, so the figures can be rebuilt right away:

```
cd sim
python figs.py          # writes sim/figs/fig1_architecture.pdf ... fig12_poison.pdf
```

To rerun the simulations, run each script from inside `sim/`, since they read
and write `./results/`. The order matters, because each one imports the previous:

| Command | Output | Time (4 cores) | Paper figures |
|---|---|---|---|
| `python sim2.py` | `results/results_v2.json` | ~4 min | 3, 5, 9 |
| `python sim3.py` | `results/results_v3.json` | ~4 min | 7, 8, 12 |
| `python sim3b.py` | `results/results_v3_poison_q.json` | ~4 min | 12 |
| `python exp4.py` | `results/results_v4.json` | <1 min | 4, 6 |

The Level-1 simulator is self-contained (Fig. 8, Fig. 2b):

```
cd level1
python xlayer_sim.py .      # writes ./results.json, about 45 s
python make_figures.py .    # level-1 PNGs, not used in the paper
```

`scripts/reproduce.sh` runs all of the above, compares the new results with
the committed ones and then rebuilds the figures:

```
bash scripts/reproduce.sh
```

Seeds are fixed in the scripts. With the pinned versions, the `sim/` outputs
match the stored files byte for byte. The Level-1 file matches to 1e-12. A
few spatial-correlation values (`e3/rho`) can differ in the last bit between
BLAS builds, so that file is compared numerically
(`scripts/compare_json.py`). The script puts the committed files back when it
finishes.

Some values in `figs.py` are entered by hand rather than read from JSON:
Fig. 2 (bar heights copied from the stored Level-2 and Level-1 results) and
Fig. 10 (Lab dataset, from a full notebook run on the 3 GB Lab stream).
Fig. 1 is a diagram.

## Real-data notebooks

`notebooks/csi_drift_check_v3.ipynb` uses the open ESP32 CSI dataset of
Brunello et al. (Zenodo, DOI 10.5281/zenodo.14212401, CC BY-NC 4.0), which is
not redistributed here. Download and unzip it next to the notebook, then run
all cells.

- `RUN_PART_B = False` skips the 3 GB Lab stream and runs only the Home part.
- `SELF_TEST = True` builds a small synthetic dataset in the same format, to
  check the notebook runs without the download.

The notebook writes `csi_drift_summary.json`. The copy from our run is in
`sim/results/` and feeds Fig. 11. Part B detects the Lab file columns itself
and stops with a message if it cannot. `part_A3_cell.py` is the RSSI-fusion
and drift-robust-subspace cell from the notebook as a standalone file.

`csi_dataset_check_dataport_optional.ipynb` does the same checks on an IEEE
DataPort dataset (paid access). It is optional and not used in the paper.

## Scope

- The Level-2 simulator uses one geometry, a Gaussian-drift channel and a
  neighbour-consistency process check.
- On the real data, only RSSI separates locations across days; CSI amplitude
  and phase structure do not survive the drift (paper, Sections VI-F and VI-H).
- The SNR and gateway-array sweeps use 3 seeds; the other experiments use 5 or
  more (paper, Appendix A).

## Citation

If you use this code, please cite the paper (see `CITATION.cff`). The archival
DOI will be added on publication.

## License

Released under the Creative Commons Attribution-NonCommercial 4.0 International
license (CC BY-NC 4.0); see `LICENSE`. You may use, modify and share the code
for non-commercial purposes with attribution. Commercial use requires written
permission from the corresponding author, Ali Ataeemh Allami (University of
Misan).
