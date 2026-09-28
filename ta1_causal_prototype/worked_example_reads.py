#!/usr/bin/env python3
"""
Worked-example reads for the public site: per-compound dose-response detail and an
inverse (trace -> ranked cause) read for four CiPA compounds.

Purpose: the site's worked examples quote per-concentration block, APD90 and ranked
mechanism hypotheses. Those numbers had no committed source. This script produces them
from the same primary artifacts the CiPA validation harness uses, so every figure on the
page traces to a run.

Compounds: dofetilide (High, clean single channel), verapamil (Low, the multichannel
miss), ranolazine (Low, the missing-INaL limit), astemizole (Intermediate, blind split).

Design
------
1. `doses`  For each compound and each multiple of free Cmax in 1-4x, apply the same
   static Hill block the validation harness applies (hERG static fit, ICaL, INa-peak),
   simulate Kernik-2019, and record every biomarker plus the fractional block of every
   measured current, including the ones the model cannot carry.
2. `grid`   Sweep the inverse_ranker hypothesis grid (singles and pairs). Sharded, because
   the pair grid is 1500 simulations at ~1.4 s each. Shard k of n runs every n-th combo.
3. `rank`   Merge the shards and rank all hypotheses against each compound's simulated
   biomarker signature at 1x and 4x free Cmax. The grid is target-independent, so one
   sweep serves every compound and every concentration.

Run (Myokit venv required):
    python worked_example_reads.py doses
    for k in 0 1 2 3 4 5 6 7; do python worked_example_reads.py grid $k 8 & done
    python worked_example_reads.py rank
"""
import csv
import itertools
import json
import os
import sys

import numpy as np

from ipsc_cm_ap_model import IPSCModel
from inverse_ranker import (BIOMARKERS, CANDIDATE_CURRENTS, CHANNEL_NAMES,
                            SCALE_GRID, absolute_scales, fit_score, rank)

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "cipa_validation", "cipa_28drug_reference.csv")
OUT_DOSES = os.path.join(HERE, "worked_example_doses.json")
OUT_RANKS = os.path.join(HERE, "worked_example_rankings.json")
SHARD = os.path.join(HERE, "worked_example_grid_shard_{k}.json")

COMPOUNDS = ["dofetilide", "verapamil", "ranolazine", "astemizole"]
CONCS = [1.0, 2.0, 3.0, 4.0]          # multiples of free Cmax, as in the CiPA harness
RANK_AT = [1.0, 4.0]

# Every current the reference panel measures, and whether Kernik-2019 + the harness
# panel can carry it. The site tables need the dropped ones as well as the kept ones.
PANEL = [
    ("hERG (static fit)", "hERG_static_IC50_nM", "hERG_static_h", "g_Kr"),
    ("hERG (dynamic fit)", "hERG_IC50_nM", "hERG_h", None),
    ("ICaL", "ICaL_IC50_nM", "ICaL_h", "g_CaL"),
    ("INa-peak", "INa_peak_IC50_nM", "INa_peak_h", "g_Na"),
    ("INaL", "INaL_IC50_nM", "INaL_h", None),
    ("Ito", "Ito_IC50_nM", "Ito_h", None),
    ("IKs", "IKs_IC50_nM", "IKs_h", None),
    ("IK1", "IK1_IC50_nM", "IK1_h", None),
]


def hill_block(conc, ic50, h):
    """Fraction blocked. Identical to cipa_validation_harness.hill_block."""
    if ic50 is None or ic50 <= 0 or conc <= 0:
        return 0.0
    return 1.0 / (1.0 + (ic50 / conc) ** h)


def num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def load_compounds():
    rows = {}
    for r in csv.DictReader(open(REF)):
        if r["drug"] in COMPOUNDS:
            rows[r["drug"]] = r
    missing = set(COMPOUNDS) - set(rows)
    if missing:
        raise SystemExit(f"not in the reference set: {sorted(missing)}")
    return rows


def model_scales(row, conc):
    """The conductance scales the harness applies at this absolute concentration."""
    herg_ic50 = num(row["hERG_static_IC50_nM"]) or num(row["hERG_IC50_nM"])
    herg_h = num(row["hERG_static_h"]) or num(row["hERG_h"]) or 1.0
    scales = {"g_Kr": 1.0 - hill_block(conc, herg_ic50, herg_h)}
    if num(row["ICaL_IC50_nM"]):
        scales["g_CaL"] = 1.0 - hill_block(conc, num(row["ICaL_IC50_nM"]),
                                           num(row["ICaL_h"]) or 1.0)
    if num(row["INa_peak_IC50_nM"]):
        scales["g_Na"] = 1.0 - hill_block(conc, num(row["INa_peak_IC50_nM"]),
                                          num(row["INa_peak_h"]) or 1.0)
    return scales


def clean(bm):
    return {k: (None if isinstance(v, float) and np.isnan(v) else
                (float(v) if isinstance(v, (int, float, np.floating)) else v))
            for k, v in bm.items()}


def cmd_doses():
    rows = load_compounds()
    model = IPSCModel()
    base = clean(model.biomarkers())
    base_apd90 = base["apd90"]
    print(f"baseline APD90 {base_apd90:.2f} ms  MDP {base['mdp']:.2f} mV  "
          f"rate {base['rate_bpm']:.2f} bpm")

    out = {"baseline": base, "concs": CONCS, "compounds": {}}
    for drug in COMPOUNDS:
        row = rows[drug]
        cmax = float(row["cmax_free_nM"])
        rec = {"set": row["set"], "true_class": row["tdp_class"], "cmax_free_nM": cmax,
               "panel": [], "doses": []}
        for label, ic50_col, h_col, gvar in PANEL:
            rec["panel"].append({
                "current": label,
                "ic50_nM": num(row[ic50_col]),
                "hill": num(row[h_col]),
                "enters_model": gvar is not None and num(row[ic50_col]) is not None,
                "conductance": gvar,
                "block_frac": {
                    str(m): (round(hill_block(m * cmax, num(row[ic50_col]),
                                              num(row[h_col]) or 1.0), 5)
                             if num(row[ic50_col]) else None)
                    for m in CONCS},
            })
        for m in CONCS:
            scales = model_scales(row, m * cmax)
            bm = clean(absolute_scales(model, scales).biomarkers())
            a90 = bm["apd90"]
            rec["doses"].append({
                "mult": m,
                "conc_nM": round(m * cmax, 6),
                "scales": {k: round(v, 5) for k, v in scales.items()},
                "block_frac": {k: round(1.0 - v, 5) for k, v in scales.items()},
                "biomarkers": bm,
                "apd90_delta_pct": (None if a90 is None
                                    else round(100.0 * (a90 - base_apd90) / base_apd90, 2)),
                "state": ("beat" if a90 is not None
                          else ("collapse" if bm["repol_failure"] or
                                np.mean([bm["mdp"], bm["peak_v"]]) > base["mdp"] + 20.0
                                else "quiescent")),
            })
            d = rec["doses"][-1]
            print(f"  {drug:12s} {m:.0f}x  block "
                  f"{ {k: round(v, 3) for k, v in d['block_frac'].items()} }  "
                  f"APD90 {a90 if a90 is None else round(a90, 1)}  "
                  f"({d['apd90_delta_pct']}%)  {d['state']}")
        out["compounds"][drug] = rec

    json.dump(out, open(OUT_DOSES, "w"), indent=1)
    print("written:", OUT_DOSES)


def all_combos():
    combos = [(c,) for c in CANDIDATE_CURRENTS]
    combos += list(itertools.combinations(CANDIDATE_CURRENTS, 2))
    jobs = []
    for combo in combos:
        for vals in itertools.product(SCALE_GRID, repeat=len(combo)):
            jobs.append((combo, vals))
    return jobs


def cmd_grid(k, n):
    jobs = all_combos()
    mine = [j for i, j in enumerate(jobs) if i % n == k]
    model = IPSCModel()
    res = []
    for i, (combo, vals) in enumerate(mine):
        scales = dict(zip(combo, vals))
        bm = absolute_scales(model, scales).biomarkers()
        res.append({
            "currents": list(combo),
            "scales": {a: float(b) for a, b in scales.items()},
            "biomarkers": {a: (None if np.isnan(b) else float(b)) for a, b in bm.items()},
            "collapsed": any(np.isnan(v) for v in bm.values()),
        })
        if i % 25 == 0:
            print(f"shard {k}: {i}/{len(mine)}", flush=True)
    json.dump(res, open(SHARD.format(k=k), "w"))
    print(f"shard {k}: wrote {len(res)} hypotheses")


def cmd_rank():
    grid = []
    k = 0
    while os.path.exists(SHARD.format(k=k)):
        grid += json.load(open(SHARD.format(k=k)))
        k += 1
    if not grid:
        raise SystemExit("no grid shards on disk; run `grid` first")
    print(f"{len(grid)} hypotheses from {k} shards")
    singles = [g for g in grid if len(g["currents"]) == 1]
    pairs = [g for g in grid if len(g["currents"]) == 2]

    doses = json.load(open(OUT_DOSES))
    out = {"n_hypotheses": len(grid), "n_singles": len(singles), "n_pairs": len(pairs),
           "baseline": doses["baseline"], "compounds": {}}

    for drug in COMPOUNDS:
        rec = doses["compounds"][drug]
        entry = {"true_class": rec["true_class"], "targets": {}}
        for d in rec["doses"]:
            if d["mult"] not in RANK_AT:
                continue
            bm = d["biomarkers"]
            target = {kk: bm[kk] for kk in BIOMARKERS if bm.get(kk) is not None}
            target["collapsed"] = bm["apd90"] is None
            truth = sorted(c for c, v in d["block_frac"].items() if v >= 0.05)
            entry["targets"][str(int(d["mult"]))] = {
                "conc_nM": d["conc_nM"],
                "target_biomarkers": target,
                "currents_blocked_over_5pct": truth,
                "block_frac": d["block_frac"],
                "singles": rank(singles, target, top_n=6),
                "pairs": rank(pairs, target, top_n=6),
            }
            print(f"\n{drug} @{d['mult']:.0f}x  truth {truth}")
            for i, h in enumerate(entry["targets"][str(int(d["mult"]))]["singles"][:3], 1):
                print(f"   single {i}. {h['currents']} {h['scales']} score {h['score']}")
            for i, h in enumerate(entry["targets"][str(int(d["mult"]))]["pairs"][:3], 1):
                print(f"   pair   {i}. {h['currents']} {h['scales']} score {h['score']}")
        out["compounds"][drug] = entry

    json.dump(out, open(OUT_RANKS, "w"), indent=1)
    print("\nwritten:", OUT_RANKS)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "doses"
    if cmd == "doses":
        cmd_doses()
    elif cmd == "grid":
        cmd_grid(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "rank":
        cmd_rank()
    else:
        raise SystemExit(__doc__)
