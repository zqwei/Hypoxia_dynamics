# Swim probability, oxygen and swim history (code)

Models of the probability that a paralysed larval zebrafish starts a swim in a 1 s bin, as a function of the oxygen level and of its own recent swims
(normoxia and hypoxia), with cross-validation and a free-running simulation of held-out blocks; a model of the oxygen change after a burst of swims; and a circuit model of the swim (motor), NEMO and astroglia dynamics under normoxia and hypoxia.

| file | content |
|---|---|
| `01_fit_swim_oxygen_models.ipynb` | data -> fits -> held-out R² / AIC -> kernels, hypoxia against normoxia swim weights, intercepts. The oxygen enters as the relative oxygen itself. Writes `fits.pkl`. |
| `02_free_running_simulation.ipynb` | reads `fits.pkl`; free runs of every held-out block, transition matrices P(state(t+k) \| state(t)), errors of the models. |
| `03_swim_burst_oxygen_model.ipynb` | one swim-to-oxygen model per condition from the bursts of swims (kernel per condition, shared exponent, gain per fish). Needs only the recordings (about 20 s). |
| `04_circuit_model_for_swimming.ipynb` | simulation of a circuit model of swimming (a CPG input drives swim events, swims drive NEMO, NEMO releases NE, NE drives the astroglia, and NE and the astroglia act back on the swim probability). |

## Data (`figshare/`)

Recordings of 7 paralysed larval zebrafish: a minimal copy of the original recordings, with only the arrays that the analysis reads, the first 60 min (N = 21 600 000 samples), values unchanged (lossless gzip), swims that start after 60 min removed. One folder per recording (`fish01` ... `fish07`, the names used in the notebooks), each with

* `data.mat` (HDF5, group `data`): `fltCh2`, `back2` (swim signal and its baseline, 6 kHz, shape 1 x N), `swimStartIndT`, `swimEndIndT`, `swimPower1` (start and end sample and power of each detected swim)
* `O2_real.mat` (HDF5): `O2_real` (oxygen, 6 kHz, shape 1 x N, relative units)
