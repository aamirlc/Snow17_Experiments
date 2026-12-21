"""Baseline LSTM on the SI S6 state-defined geographic folds.

Reviewer concern addressed (round 2, comment 2): the geographic holdout (SI S6) reported
only the hybrid model, so it could not show whether the hybrid structure improves
geographic transfer. This wrapper runs the baseline LSTM on *exactly* the same folds and
sites as ``hybrid_geographic_holdout.py`` by sharing one fold table (``--fold-csv``;
created on first use, then re-used). Configuration = Table 2 (hidden 64, 1 layer, no
dropout, lr 1e-3, batch 256, sequence 365) and S6 training (all years, 80/20 site split
of the three training regions, up to 20 epochs, early-stopping patience 6).

Defaults injected here (any of them can be overridden on the command line):
  --model baseline --fold-source geographic --epochs 20 --patience 6
  --hidden-size 64 --batch-size 256 --lr 1e-3 --seq-length 365
The baseline architecture defaults to ``--baseline-arch mirror`` (same LSTM, inputs and
per-time-step linear head as the hybrid's LSTM, output = z-scored SWE); use
``--baseline-arch regional`` for the published Exp 2 head. All other options: see
``spatial_holdout.py --help``.
"""
import sys

import spatial_holdout

DEFAULTS = {"--model": "baseline", "--fold-source": "geographic", "--epochs": "20",
            "--patience": "6", "--hidden-size": "64", "--batch-size": "256", "--lr": "1e-3",
            "--seq-length": "365", "--exp-label": "geo"}


def inject(defaults):
    argv = sys.argv[1:]
    given = {a.split("=")[0] for a in argv if a.startswith("--")}
    extra = []
    for k, v in defaults.items():
        if k not in given:
            extra += [k, v]
    sys.argv = [sys.argv[0]] + extra + argv


if __name__ == "__main__":
    inject(DEFAULTS)
    spatial_holdout.main()
