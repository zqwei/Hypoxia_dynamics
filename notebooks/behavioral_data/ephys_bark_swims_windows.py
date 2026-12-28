"""Swims (swimPower1, onset) and normoxia / hypoxia windows of the bARK recordings (gfap-gc6f, gfap-bARK) with ephys, in
/nearline/ahrens/rongwei/nrs_data/gfap-gc6f_bARK/<recording>/ephys/analysis/data.mat.
Same interface as ephys_swims_windows.py (SW, REC, WIN_REC, GROUP_OF, USED, COND, GROUPS), so that the cells that use it only need the module name changed.
There is no O2 trace in these files and the workbook Fig1_ephys_20250722.xlsx lists no sweeps for them (Log_list: 'Norm/Low/Norm', 60 min): the windows are the STANDARD ones (WINDOWS), the same for every recording."""
import warnings
from glob import glob
from pathlib import Path
import numpy as np, pandas as pd
from h5py import File
warnings.filterwarnings('ignore')

DATA_DIR = Path('/nearline/ahrens/rongwei/nrs_data/gfap-gc6f_bARK')
SR = 6000                                                     # sampling rate (Hz) of the recordings
WINDOWS = {'normoxia': (5.0, 20.0), 'hypoxia': (25.0, 40.0)}  # minutes, the same for every recording (as the default of ephys_swims_windows.py)
COND = list(WINDOWS)
FILES = sorted(glob(str(DATA_DIR / '*' / 'ephys' / 'analysis' / 'data.mat')))
GROUPS = ['grating', 'OMR']                                   # the visual stimulus of the recording (from the folder name; 10 s grating / 30 s interval, or OMR)

def kind(name): return 'OMR' if 'omr' in name.lower() else 'grating'
SWIMS, REC = [], []
for fn in FILES:
    name = Path(fn).parents[2].name
    with File(fn, 'r') as f:
        d = f['data']; g = lambda k: np.asarray(d[k][()]).squeeze().astype(float)
        st, en, pw = g('swimStartIndT'), g('swimEndIndT'), g('swimPower1'); n_samples = d['ch1'].shape[-1]      # swim on and off (sample index) and the swim power (one value per swim)
    assert len(st) == len(en) == len(pw), (name, len(st), len(en), len(pw))
    REC.append(dict(recording=name, minutes=n_samples / SR / 60, swims=len(st), group=kind(name)))
    SWIMS.append(pd.DataFrame(dict(recording=name, onset_min=st / SR / 60, duration_s=(en - st) / SR, vigor=pw)))
SW = pd.concat(SWIMS, ignore_index=True); REC = pd.DataFrame(REC).set_index('recording')
GROUP_OF = REC.group.to_dict()
USED = list(REC.index)
WIN_REC = {r: dict(WINDOWS) for r in USED}
