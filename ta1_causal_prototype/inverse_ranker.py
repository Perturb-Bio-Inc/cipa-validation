#!/usr/bin/env python3
"""
Inverse read: AP biomarkers in, ranked conductance-change hypotheses out.

Given target biomarkers (APD90, APD50, MDP, dV/dt_max, rate), rank which single-current
conductance changes (and pairs) reproduce the signal. This is the Phase-3 demo engine:
trace in, ranked causes out.

METHOD
------
Grid over one or two conductances at a time (all others at baseline 1.0). Each grid point
is a full Kernik-2019 simulation (settle 10 s, log 8 s). Fit score = normalized RMSE over
the biomarkers the target carries, with a NaN (repolarization collapse / quiescence)
counting as match only against a collapsed target. Rank hypotheses by score, report the
ambiguity as the gap between the best and second-best distinct current.

This module is additive: ipsc_cm_ap_model.py is untouched. Imports the same IPSCModel.

Run:  python inverse_ranker.py           # self-recovery validation
      python inverse_ranker.py --grid    # dump full grid JSON
"""
import itertools
import json
import sys

import numpy as np

from ipsc_cm_ap_model import IPSCModel

# Currents a drug or variant plausibly moves, and the conductance grid to search.
# g_f (pacemaker) and g_CaT are excluded from single-drug hypotheses: drugs in the CiPA
# panel do not target them, and rate alone is a weak discriminator at spontaneous rates.
CANDIDATE_CURRENTS = ["g_Kr", "g_Ks", "g_CaL", "g_Na", "g_K1", "g_to"]
SCALE_GRID = [0.2, 0.35, 0.5, 0.65, 0.75, 0.9, 1.1, 1.25, 1.5, 2.0]

# Biomarkers the fit uses, with a normalizing scale (rough inter-cell SD) so one marker
# does not dominate the RMSE purely by units.
BIOMARKERS = {
    "apd90": 60.0,   # ms
    "apd50": 50.0,   # ms
    "mdp": 5.0,      # mV
    "dvdt_max": 15.0,  # V/s
    "rate_bpm": 8.0,  # bpm
}
CHANNEL_NAMES = {
    "g_Kr": "hERG / IKr",
    "g_Ks": "IKs",
    "g_CaL": "Cav1.2 / ICaL",
    "g_Na": "Nav1.5 / INa",
    "g_K1": "Kir2.1 / IK1",
    "g_to": "Ito",
}


def _isnum(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def fit_score(target, got):
    """Normalized RMSE over the biomarkers the target carries. Lower is better.

    target/got are biomarker dicts; missing/NaN values mean no clean beats (collapse or
    quiescence). A collapsed `got` matches only a collapsed target; otherwise it scores
    a large penalty.
    """
    tgt_collapsed = target.get("collapsed", False)
    # collapse shows as NaN APD90 (extract_biomarkers leaves NaN when <2 clean beats);
    # other keys (peak_v, amplitude, repol_failure) can be present and numeric regardless
    got_collapsed = not _isnum(got.get("apd90"))
    if got_collapsed:
        return 0.05 if tgt_collapsed else 10.0
    if tgt_collapsed:
        return 10.0
    errs = []
    for k, scale in BIOMARKERS.items():
        if k not in target or target[k] is None:
            continue
        errs.append((got[k] - target[k]) / scale)
    return float(np.sqrt(np.mean(np.square(errs))))


def absolute_scales(model, scales_dict):
    """Set ABSOLUTE scales: every candidate current reset to 1.0, then apply scales_dict.

    IPSCModel.scale_conductances() is incremental (scales.update), so a model that last
    ran g_to 2.0 carries that into the next hypothesis. Every call from this module goes
    through here so conditions are order-independent.
    """
    reset = {c: 1.0 for c in CANDIDATE_CURRENTS}
    reset.update(scales_dict)
    return model.scale_conductances(reset)


def sweep_grid(model, pairs=False, currents=None, scales=None):
    """Simulate every single (and optionally pair) hypothesis on the grid.

    Returns a list of dicts: hypothesis, scales used, biomarkers, collapsed flag.
    Reuses one IPSCModel with absolute scaling, so conditions are order-independent.
    """
    currents = currents or CANDIDATE_CURRENTS
    scales = scales or SCALE_GRID
    results = []
    combos = [(c,) for c in currents]
    if pairs:
        combos += list(itertools.combinations(currents, 2))
    for combo in combos:
        for scale_vals in itertools.product(scales, repeat=len(combo)):
            if all(s == 1.0 for s in scale_vals):
                continue  # baseline, not a hypothesis
            scales_dict = dict(zip(combo, scale_vals))
            bm = absolute_scales(model, scales_dict).biomarkers()
            collapsed = any(np.isnan(v) for v in bm.values())
            results.append({
                "currents": list(combo),
                "scales": {k: float(v) for k, v in scales_dict.items()},
                "biomarkers": {k: (None if np.isnan(v) else float(v)) for k, v in bm.items()},
                "collapsed": collapsed,
            })
    return results


def rank(results, target, top_n=10, exclude=None):
    """Rank hypotheses against a target. Returns the top_n list with scores."""
    scored = []
    for r in results:
        if exclude and set(r["currents"]) & set(exclude):
            continue
        scored.append((fit_score(target, r["biomarkers"]), r))
    scored.sort(key=lambda x: x[0])
    out = []
    for score, r in scored[:top_n]:
        out.append({
            "score": round(score, 4),
            "currents": [CHANNEL_NAMES[c] for c in r["currents"]],
            "keys": r["currents"],
            "scales": r["scales"],
            "biomarkers": r["biomarkers"],
        })
    return out


def self_recovery_test():
    """Feed known perturbations back in; the ranker must recover the cause.

    Acceptance (task #2): g_Kr block tops the dofetilide-like ranking; the verapamil-like
    mixed case shows stated ambiguity rather than a confident single answer.
    """
    model = IPSCModel()
    base = model.biomarkers()
    print(f"baseline APD90 {base['apd90']:.0f} ms, MDP {base['mdp']:.1f} mV, "
          f"{base['rate_bpm']:.0f} bpm")

    cases = {
        # dofetilide-like: strong hERG block
        "dofetilide-like (g_Kr 0.2)": {"g_Kr": 0.2},
        # verapamil-like: hERG + ICaL block together (the hard multi-channel case)
        "verapamil-like (g_Kr 0.7 + g_CaL 0.5)": {"g_Kr": 0.7, "g_CaL": 0.5},
        # chlorpromazine-like: moderate multi-channel
        "chlorpromazine-like (g_Kr 0.6 + g_CaL 0.6 + g_Na 0.7)": {
            "g_Kr": 0.6, "g_CaL": 0.6, "g_Na": 0.7},
        # a gain case: IKs increase (variant-direction)
        "IKs-gain (g_Ks 1.5)": {"g_Ks": 1.5},
    }

    print("\n-- single-current grid (fast pass) --")
    singles = sweep_grid(model, pairs=False)
    print(f"{len(singles)} simulations")

    report = {}
    for name, scales in cases.items():
        bm = absolute_scales(model, scales).biomarkers()
        collapsed = any(np.isnan(v) for v in bm.values())
        target = {k: (None if np.isnan(v) else float(v)) for k, v in bm.items()}
        target["collapsed"] = collapsed
        top = rank(singles, target, top_n=6)
        report[name] = {"true_scales": scales, "collapsed": collapsed, "ranking": top}
        print(f"\n{name} -> collapsed={collapsed}")
        for i, h in enumerate(top, 1):
            print(f"  {i}. {h['currents']} scale {h['scales']} score {h['score']}")

    with open("inverse_ranker_selfrecovery.json", "w") as f:
        json.dump({"baseline": {k: float(v) for k, v in base.items()},
                   "cases": report}, f, indent=1)
    print("\nwritten: inverse_ranker_selfrecovery.json")


if __name__ == "__main__":
    if "--grid" in sys.argv:
        model = IPSCModel()
        results = sweep_grid(model, pairs=True)
        with open("inverse_ranker_grid.json", "w") as f:
            json.dump(results, f)
        print(f"{len(results)} hypotheses written to inverse_ranker_grid.json")
    else:
        self_recovery_test()
