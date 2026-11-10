"""Hybrid (LSTM -> SNOW-17) model on the SI S6 state-defined geographic folds.

Reviewer concern addressed (round 2, comment 2): no geographic-holdout training script
exists in the repository (the S6 numbers cannot be reproduced from the archived code), and
the baseline must be run on identical folds. This wrapper reruns the hybrid with the A1
fixes on the shared fold table (``--fold-csv``) used by ``baseline_geographic_holdout.py``.
S6 configuration: all years, 80/20 site split of the three training regions, up to 20
epochs, early-stopping patience 6; Table 2 architecture (hidden 64, batch 256, lr 1e-3,
sequence 365). Lat/elev are LSTM inputs (decision D1) unless ``--no-statics``.

Defaults injected here (overridable): --model hybrid --fold-source geographic --epochs 20
--patience 6 --hidden-size 64 --batch-size 256 --lr 1e-3 --seq-length 365.
Other options (e.g. ``--param-mode static_seq`` for the static ablation on these folds):
see ``spatial_holdout.py --help``.
"""
import spatial_holdout
from baseline_geographic_holdout import inject

DEFAULTS = {"--model": "hybrid", "--fold-source": "geographic", "--epochs": "20",
            "--patience": "6", "--hidden-size": "64", "--batch-size": "256", "--lr": "1e-3",
            "--seq-length": "365", "--exp-label": "geo"}

if __name__ == "__main__":
    inject(DEFAULTS)
    spatial_holdout.main()
