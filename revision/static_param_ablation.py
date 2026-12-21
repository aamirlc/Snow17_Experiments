"""Static-parameter and reduced-forcing ablations of the hybrid model (Exp 2 and Exp 3/S6).

Reviewer concern addressed (round 2, comment 3, and the AE's ablation request): the claim
that SNOW-17's main limitation is time-invariant parameters is not isolated, because the
regional hybrid differs from site-wise SNOW-17 in data volume, inputs, optimiser,
parameterisation *and* temporal variability. These variants change ONE factor at a time
relative to the dynamic hybrid, with everything else (data, folds, sites, seeds, loss,
epochs, architecture) identical:

  --variant dynamic      reference dynamic hybrid (8 parameters per time step).
  --variant static_seq   same LSTM, but its outputs are collapsed to ONE parameter set per
                         365-day input sequence (``--collapse mean``: mean of the pre-sigmoid
                         outputs over the sequence; ``--collapse last``: output at the final
                         step, i.e. from the final hidden state) and broadcast as constants
                         over the sequence before SNOW-17. Isolates *temporal variability*.
  --variant static_site  MLP on (normalised) lat/elev only -> one constant parameter set per
                         site, independent of forcing: a regional neural parameter-transfer
                         baseline ("parameters fixed in time for each site").
  --variant p_tmean      dynamic hybrid whose LSTM sees only precipitation and mean
                         temperature (the two forcings SNOW-17 itself uses) [+ lat/elev];
                         isolates the extra information in Tmin/Tmax.

  --experiment exp2      regional temporal split (temporal_regional.py)
  --experiment exp3      cluster spatial holdout (spatial_holdout.py --fold-source cluster)
  --experiment geo       S6 geographic holdout (spatial_holdout.py --fold-source geographic)

Every other option is passed through unchanged to the core script, e.g.

  python static_param_ablation.py --experiment exp2 --variant static_seq \
      --data-path D --metadata-csv M --sites-csv S --out-dir O --seed 42 --device cuda:0
  python static_param_ablation.py --experiment exp3 --variant p_tmean --fold-csv folds_exp3.csv ...

Outputs are those of the core scripts (see rev_common.py), in a run directory whose name
encodes the variant (e.g. ``exp2_hybrid_static_seq-mean_h64_seed42``).
"""

import argparse
import sys

VARIANTS = {
    "dynamic": ["--param-mode", "dynamic"],
    "static_seq": ["--param-mode", "static_seq"],
    "static_site": ["--param-mode", "static_site"],
    "p_tmean": ["--param-mode", "dynamic", "--forcings", "p_tmean"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 add_help=True)
    ap.add_argument("--experiment", choices=["exp2", "exp3", "geo"], required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    args, rest = ap.parse_known_args()
    argv = ["--model", "hybrid"] + VARIANTS[args.variant] + rest
    if args.experiment == "exp2":
        import temporal_regional

        sys.argv = ["temporal_regional.py"] + argv
        temporal_regional.main()
    else:
        import spatial_holdout

        src = "geographic" if args.experiment == "geo" else "cluster"
        extra = ["--fold-source", src, "--exp-label", args.experiment]
        if args.experiment == "geo" and "--epochs" not in rest:
            extra += ["--epochs", "20", "--patience", "6"]
        sys.argv = ["spatial_holdout.py"] + extra + argv
        spatial_holdout.main()


if __name__ == "__main__":
    main()
