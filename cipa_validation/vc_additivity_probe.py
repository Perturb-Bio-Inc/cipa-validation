#!/usr/bin/env python3
"""
In-silico variant x drug ADDITIVITY probe on the Kernik-2019 iPSC-CM model.

variant_susceptibility.py already showed that drugs safe in a healthy cell
collapse a variant cell ("does it collapse"). This asks the sharper question:
does effect(variant + drug) on APD90 / collapse-margin DEPART from effect(variant) + effect(drug)?
i.e. measure the non-additive residual, not just the collapse.

Interaction (difference-in-differences on APD90, the standard 2-way interaction):
    residual = APD90(variant, drug) - APD90(variant, no drug)
                                    - APD90(healthy, drug) + APD90(healthy, no drug)
             = A_vd - A_v - A_d + A_0
  residual  = 0  -> additive (variant and drug effects superpose; the additive baseline is truth)
  residual  > 0  -> super-additive (the interaction is real; a low-reserve cell amplifies the drug)
When the joint condition tips into repolarization collapse, APD90 is undefined (NaN): additivity
predicts a FINITE prolonged APD, reality is failure — a threshold nonlinearity, super-additive by
construction. Those are reported via the collapse-margin (lowest xCmax that collapses the cell).

Efficiency: ONE IPSCModel instance, reused via scale_conductances() (reset + set_constant, NO
model rebuild / no CVODE recompile per condition). scipy/numpy only, no installs.

Run: python vc_additivity_probe.py
Outputs: prints a report and writes vc_additivity_probe_results.csv + .json next to this file.
"""
import os, sys, csv, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cipa_validation_harness as H  # load_drugs, hill_block
TA1 = os.path.join(HERE, "..", "ta1_causal_prototype")
sys.path.insert(0, TA1)
from ipsc_cm_ap_model import IPSCModel, extract_biomarkers, CONDUCTANCE_VARS  # noqa: E402

# Variant backgrounds = channelopathy conductance exemplars (same as A5, hand-set channel changes).
VARIANTS = {
    "LQT2_mild": {"g_Kr": 0.7},   # KCNH2/hERG loss-of-function, real margin to the cliff
    "LQT2_mod":  {"g_Kr": 0.5},   # near the collapse cliff, stress case
    "LQT1":      {"g_Ks": 0.5},   # KCNQ1/IKs loss, weak lever at rest (honest control)
}
# hERG-active exemplars + one Ca-blocker contrast, drawn from the CiPA reference set (cipa_28drug_reference.csv).
DRUG_NAMES = ["dofetilide", "sotalol", "cisapride", "quinidine", "verapamil"]
CONCS = [1.0, 2.0, 3.0, 4.0]      # multiples of free Cmax

# every conductance we ever touch, so each condition sets a COMPLETE scale dict (clean state
# on a reused sim; scale_conductances leaves unnamed conductances at their prior value).
TOUCHED = ["g_Kr", "g_Ks", "g_CaL", "g_Na"]


def drug_scales(drug, conc):
    """Multiplicative conductance scales from a drug's multichannel Hill block at `conc`."""
    s = {}
    s["g_Kr"] = 1.0 - H.hill_block(conc, drug["herg_ic50"], drug["herg_h"]) if drug["herg_ic50"] else 1.0
    s["g_CaL"] = 1.0 - H.hill_block(conc, drug["ical_ic50"], drug["ical_h"]) if drug["ical_ic50"] else 1.0
    s["g_Na"] = 1.0 - H.hill_block(conc, drug["ina_ic50"], drug["ina_h"]) if drug["ina_ic50"] else 1.0
    s["g_Ks"] = 1.0
    return s


def combine(variant, drug_s):
    """effective g = variant_scale * drug_block, on every touched conductance (1.0 default)."""
    out = {ch: 1.0 for ch in TOUCHED}
    out.update(variant)
    for ch, v in drug_s.items():
        out[ch] = out.get(ch, 1.0) * v
    return out


def run(model, scales):
    """Set a complete scale dict on the reused model and return (apd90, collapsed_bool)."""
    full = {ch: 1.0 for ch in CONDUCTANCE_VARS}   # reset every conductance to baseline
    full.update(scales)
    model.scale_conductances(full)
    t, v = model.simulate()
    bm = extract_biomarkers(t, v)
    a90 = bm["apd90"]
    if not np.isnan(a90):
        return a90, False
    collapsed = bool(np.mean(v) > model._mdp0 + 20.0) or bm["repol_failure"]
    return float("nan"), collapsed


def main():
    drugs = {d["drug"]: d for d in H.load_drugs()}
    for n in DRUG_NAMES:
        if n not in drugs:
            raise SystemExit(f"drug {n!r} not in CiPA reference — cannot assemble grid")
    model = IPSCModel()

    # healthy drug-free reference A_0 and healthy MDP (the collapse reference), one run
    model.scale_conductances({ch: 1.0 for ch in CONDUCTANCE_VARS})
    t, v = model.simulate()
    model._mdp0 = float(np.min(v))
    A0 = extract_biomarkers(t, v)["apd90"]
    print(f"healthy drug-free APD90 (A_0) = {A0:.1f} ms,  MDP = {model._mdp0:.1f} mV\n")

    Av = {}
    for vn, vs in VARIANTS.items():
        a, c = run(model, vs)
        Av[vn] = a
        print(f"variant {vn:10s} drug-free APD90 (A_v) = "
              f"{'COLLAPSE' if np.isnan(a) else f'{a:.1f} ms':>10s}  (delta {'' if np.isnan(a) else f'{a-A0:+.1f} ms'})")
    print()

    # drug-only in healthy: A_d(conc); and collapse-margin in healthy
    Ad = {}          # (drug, conc) -> apd90
    healthy_collapse = {}   # drug -> lowest xCmax collapsing healthy, or None
    for n in DRUG_NAMES:
        d = drugs[n]
        healthy_collapse[n] = None
        for c in CONCS:
            a, col = run(model, drug_scales(d, c * d["cmax"]))
            Ad[(n, c)] = a
            if np.isnan(a) and col and healthy_collapse[n] is None:
                healthy_collapse[n] = c

    # joint variant x drug, and the non-additive residual
    rows = []
    for vn, vs in VARIANTS.items():
        for n in DRUG_NAMES:
            d = drugs[n]
            var_collapse = None
            for c in CONCS:
                a_vd, col = run(model, combine(vs, drug_scales(d, c * d["cmax"])))
                a_d = Ad[(n, c)]
                a_v = Av[vn]
                if np.isnan(a_vd) and col and var_collapse is None:
                    var_collapse = c
                # residual is defined only where all four APD90 are finite (beating)
                if not any(np.isnan(x) for x in (a_vd, a_v, a_d, A0)):
                    resid = a_vd - a_v - a_d + A0
                    add_pred = a_v + a_d - A0
                else:
                    resid = float("nan")
                    add_pred = (a_v + a_d - A0) if not any(np.isnan(x) for x in (a_v, a_d, A0)) else float("nan")
                rows.append(dict(
                    variant=vn, drug=n, cls=d["cls"], conc_xcmax=c,
                    A0=round(A0, 1),
                    A_v=None if np.isnan(a_v) else round(a_v, 1),
                    A_d=None if np.isnan(a_d) else round(a_d, 1),
                    A_vd=None if np.isnan(a_vd) else round(a_vd, 1),
                    additive_pred=None if np.isnan(add_pred) else round(add_pred, 1),
                    residual_ms=None if np.isnan(resid) else round(resid, 1),
                    residual_frac_A0=None if np.isnan(resid) else round(resid / A0, 3),
                    joint_collapse=bool(np.isnan(a_vd) and col),
                ))
            # collapse-margin shift for this pair
            print(f"  {vn:10s} x {n:11s} ({d['cls']:12s}): "
                  f"healthy collapse @ {healthy_collapse[n] or '>4'}x, variant collapse @ {var_collapse or '>4'}x")

    # ---- report the residuals at 1x Cmax (cleanest, mostly finite) ----
    print("\n" + "=" * 78)
    print("NON-ADDITIVE RESIDUAL at 1x Cmax  (residual = A_vd - A_v - A_d + A_0; >0 super-additive)")
    print("=" * 78)
    for r in rows:
        if r["conc_xcmax"] != 1.0:
            continue
        if r["residual_ms"] is None:
            note = "joint COLLAPSE — additive predicted %s ms, observed failure (threshold nonlinearity)" % (
                r["additive_pred"] if r["additive_pred"] is not None else "n/a")
            print(f"  {r['variant']:10s} x {r['drug']:11s}: {note}")
        else:
            print(f"  {r['variant']:10s} x {r['drug']:11s}: residual = {r['residual_ms']:+.1f} ms "
                  f"({r['residual_frac_A0']*100:+.1f}% of A_0)  [A_vd={r['A_vd']}, additive_pred={r['additive_pred']}]")

    # summary stats over all FINITE residuals
    fin = [r["residual_ms"] for r in rows if r["residual_ms"] is not None]
    coll = sum(1 for r in rows if r["joint_collapse"])
    print(f"\nfinite residuals: n={len(fin)}, mean={np.mean(fin):+.1f} ms, "
          f"max={np.max(fin):+.1f} ms, min={np.min(fin):+.1f} ms, "
          f"|median|={np.median(np.abs(fin)):.1f} ms")
    print(f"joint conditions that collapse (undefined-additive / threshold nonlinearity): {coll}")

    with open(os.path.join(HERE, "vc_additivity_probe_results.csv"), "w", newline="") as fh:
        cols = list(rows[0].keys())
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow(r)
    json.dump({"A0_ms": round(A0, 1), "healthy_mdp_mv": round(model._mdp0, 1),
               "A_v_ms": {k: (None if np.isnan(v) else round(v, 1)) for k, v in Av.items()},
               "residual_summary": {"n_finite": len(fin), "mean_ms": round(float(np.mean(fin)), 2),
                                    "max_ms": round(float(np.max(fin)), 2),
                                    "min_ms": round(float(np.min(fin)), 2),
                                    "n_joint_collapse": coll},
               "rows": rows}, open(os.path.join(HERE, "vc_additivity_probe_summary.json"), "w"), indent=2)
    print("\nwrote vc_additivity_probe_results.csv + summary.json")


if __name__ == "__main__":
    main()
