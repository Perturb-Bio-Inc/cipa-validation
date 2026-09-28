#!/usr/bin/env python3
"""
MYH7 stress test: literature-informed conductance projection into Kernik-2019.

vc_additivity_probe.py established the necessary condition: Kernik has eight
ionic conductances, zero sarcomeric parameters, no mechanical state, so MYH7 cannot be written
into it directly. It could NOT test the obvious reviewer counter: "then just project the
published HCM ionic remodelling onto the conductances Kernik does consume, and the mechanistic
model predicts MYH7 x drug after all."

This runs that counter. The projection vector is the HCM remodelling measured in human HCM
myectomy myocytes (Coppini 2013) as encoded by Passini et al. 2016 (J Mol Cell Cardiol 96:72-81,
PMC4915817), which is the field-standard in-silico HCM parametrisation.

Encodings compared on the SAME variant x drug grid as vc_additivity_probe.py:
  (a) none        MYH7 = identity. The vc_additivity_probe.py baseline: the model predicts NO variant effect,
                  so every non-additive residual is exactly 0 by construction.
  (b) lit_full    full literature projection: conductances + reachable handler parameters.
  (b') lit_gonly  conductance-only subset (the 8-var CONDUCTANCE_VARS interface vc_additivity_probe.py audited).
  (c) lit_x0.5 / lit_x1.5   sensitivity band, each shift MAGNITUDE scaled by 0.5 / 1.5.

Metrics per cell: APD90, collapse margin, and the difference-in-differences non-additive
residual against the additive prediction, identical definition to vc_additivity_probe.py.

Efficiency: one IPSCModel instance, reused. Run: python vc_myh7_w3_stress_test.py
Outputs: vc_myh7_w3_stress_test_results.csv + _summary.json next to this file.
"""
import os, sys, csv, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cipa_validation_harness as H
from vc_additivity_probe import drug_scales, DRUG_NAMES, CONCS
TA1 = os.path.join(HERE, "..", "ta1_causal_prototype")
sys.path.insert(0, TA1)
from ipsc_cm_ap_model import IPSCModel, extract_biomarkers, CONDUCTANCE_VARS  # noqa: E402

# ---------------------------------------------------------------------------
# Literature-informed HCM remodelling, as multiplicative scales on Kernik parameters.
# Source: Passini et al. 2016 §2.4 "Building the HCM population" (PMC4915817), which encodes
# the voltage-clamp and mRNA measurements of Coppini et al. 2013 (Circulation 127:575-84)
# in human HCM myectomy myocytes.
#   INaL +165%, ICaL +40%, Ito -70%, IK1 -30%, IKr/IKs -45%, Jup -25%, Jrel -20%,
#   INCX +30%, INaK -30%, INab +165%, KTRPN -50%, cell volume +90%,
#   ICaL inactivation tau +35% (fast) / +20% (slow).
# Kernik-reachable subset only; the unreachable ones are listed in UNMAPPED.
LIT_CONDUCTANCE = {          # the 8-var CONDUCTANCE_VARS interface
    "g_CaL": 1.40,           # ICaL +40%
    "g_to":  0.30,           # Ito  -70%
    "g_K1":  0.70,           # IK1  -30%
    "g_Kr":  0.55,           # IKr  -45%
    "g_Ks":  0.55,           # IKs  -45%
}
LIT_HANDLER = {              # reachable beyond the conductance interface (set directly)
    "inaca.kNaCa":  1.30,    # INCX +30%
    "inak.PNaK":    0.70,    # INaK -30%
    "iup.VmaxUp":   0.75,    # SERCA / Jup -25%
    "irel.ks":      0.80,    # RyR release / Jrel -20%
}
UNMAPPED = {
    "INaL +165%": "Kernik-2019 has no distinct late-sodium current (vc_additivity_probe.py caveat 3)",
    "INab +165%": "no background-Na conductance parameter exposed in the CellML",
    "KTRPN -50%": "no troponin / myofilament Ca buffer with a settable affinity",
    "cell volume +90%": "Kernik currents are already capacitance-normalised (mS/uF)",
    "ICaL inactivation tau +35%/+20%": "kinetics, not a maximal-conductance scale; would need "
                                       "equation surgery on ical, out of scope for a scaling probe",
}


def band(base, k):
    """Scale each shift MAGNITUDE by k: scale -> 1 + k*(scale-1). Clipped at 0 (full block)."""
    return {p: max(0.0, 1.0 + k * (s - 1.0)) for p, s in base.items()}


ENCODINGS = {
    "a_none":      ({}, {}),
    "b_lit_full":  (LIT_CONDUCTANCE, LIT_HANDLER),
    "b_lit_gonly": (LIT_CONDUCTANCE, {}),
    "c_lit_x0.5":  (band(LIT_CONDUCTANCE, 0.5), band(LIT_HANDLER, 0.5)),
    "c_lit_x1.5":  (band(LIT_CONDUCTANCE, 1.5), band(LIT_HANDLER, 1.5)),
}

_HANDLER_BASE = {}


def run(model, cond_scales, handler_scales):
    """Set a COMPLETE parameter state on the reused model; return (apd90, collapsed)."""
    full = {ch: 1.0 for ch in CONDUCTANCE_VARS}
    full.update(cond_scales)
    model.scale_conductances(full)
    for q, b in _HANDLER_BASE.items():          # always set all four: reset does not clear them
        model.sim.set_constant(q, b * handler_scales.get(q, 1.0))
    t, v = model.simulate()
    bm = extract_biomarkers(t, v)
    a90 = bm["apd90"]
    if not np.isnan(a90):
        return a90, False
    collapsed = bool(np.mean(v) > model._mdp0 + 20.0) or bm["repol_failure"]
    return float("nan"), collapsed


def combine(cond, drug_s):
    out = {ch: 1.0 for ch in ["g_Kr", "g_Ks", "g_CaL", "g_Na", "g_to", "g_K1"]}
    out.update(cond)
    for ch, v in drug_s.items():
        out[ch] = out.get(ch, 1.0) * v
    return out


def main():
    drugs = {d["drug"]: d for d in H.load_drugs()}
    model = IPSCModel()
    for q in LIT_HANDLER:
        _HANDLER_BASE[q] = float(model.model.get(q).eval())
    print("handler baselines:", {k: round(v, 8) for k, v in _HANDLER_BASE.items()}, "\n")

    # healthy drug-free reference
    A0, _ = run(model, {}, {})
    model.scale_conductances({ch: 1.0 for ch in CONDUCTANCE_VARS})
    t, v = model.simulate()
    model._mdp0 = float(np.min(v))
    A0 = extract_biomarkers(t, v)["apd90"]
    print(f"healthy drug-free APD90 (A_0) = {A0:.1f} ms, MDP = {model._mdp0:.1f} mV\n")

    # drug-only in the healthy cell + healthy collapse margin
    Ad, healthy_collapse = {}, {}
    for n in DRUG_NAMES:
        d = drugs[n]
        healthy_collapse[n] = None
        for c in CONCS:
            a, col = run(model, drug_scales(d, c * d["cmax"]), {})
            Ad[(n, c)] = a
            if np.isnan(a) and col and healthy_collapse[n] is None:
                healthy_collapse[n] = c
    print("healthy collapse margins:", {n: (healthy_collapse[n] or ">4") for n in DRUG_NAMES}, "\n")

    rows, Av = [], {}
    for enc, (cond, handler) in ENCODINGS.items():
        a_v, _ = run(model, cond, handler)
        Av[enc] = a_v
        print(f"MYH7 encoding {enc:13s} drug-free APD90 (A_v) = "
              f"{'COLLAPSE' if np.isnan(a_v) else f'{a_v:.1f} ms':>10s}"
              f"  (delta vs A_0 {'n/a' if np.isnan(a_v) else f'{a_v-A0:+.1f} ms'})")
        for n in DRUG_NAMES:
            d = drugs[n]
            var_collapse = None
            for c in CONCS:
                a_vd, col = run(model, combine(cond, drug_scales(d, c * d["cmax"])), handler)
                a_d = Ad[(n, c)]
                if np.isnan(a_vd) and col and var_collapse is None:
                    var_collapse = c
                fin = not any(np.isnan(x) for x in (a_vd, a_v, a_d, A0))
                resid = (a_vd - a_v - a_d + A0) if fin else float("nan")
                add_pred = (a_v + a_d - A0) if not any(np.isnan(x) for x in (a_v, a_d, A0)) else float("nan")
                rows.append(dict(
                    encoding=enc, drug=n, cls=d["cls"], conc_xcmax=c,
                    A0=round(A0, 1),
                    A_v=None if np.isnan(a_v) else round(a_v, 1),
                    A_d=None if np.isnan(a_d) else round(a_d, 1),
                    A_vd=None if np.isnan(a_vd) else round(a_vd, 1),
                    additive_pred=None if np.isnan(add_pred) else round(add_pred, 1),
                    residual_ms=None if np.isnan(resid) else round(resid, 1),
                    residual_frac_A0=None if np.isnan(resid) else round(resid / A0, 3),
                    joint_collapse=bool(np.isnan(a_vd) and col),
                    healthy_collapse_x=healthy_collapse[n],
                    variant_collapse_x=None,   # backfilled below: not known until all concs run
                ))
            for r in rows:                     # backfill the margin for this (encoding, drug)
                if r["encoding"] == enc and r["drug"] == n:
                    r["variant_collapse_x"] = var_collapse
            print(f"    x {n:11s} ({d['cls']:12s}): healthy collapse @ "
                  f"{healthy_collapse[n] or '>4'}x, MYH7 collapse @ {var_collapse or '>4'}x")

    # ---- per-encoding summary ----
    print("\n" + "=" * 84)
    print("NON-ADDITIVE SIGNAL BY MYH7 ENCODING (residual = A_vd - A_v - A_d + A_0)")
    print("=" * 84)
    summary = {}
    for enc in ENCODINGS:
        sub = [r for r in rows if r["encoding"] == enc]
        fin = [r["residual_ms"] for r in sub if r["residual_ms"] is not None]
        coll = sum(1 for r in sub if r["joint_collapse"])
        marg = sum(1 for r in sub if r["conc_xcmax"] == 1.0 and
                   (r["variant_collapse_x"] or 99) < (r["healthy_collapse_x"] or 99))
        summary[enc] = dict(
            A_v_ms=None if np.isnan(Av[enc]) else round(Av[enc], 1),
            n_finite=len(fin),
            mean_abs_residual_ms=round(float(np.mean(np.abs(fin))), 2) if fin else None,
            max_abs_residual_ms=round(float(np.max(np.abs(fin))), 2) if fin else None,
            n_joint_collapse=coll,
            n_drugs_margin_closed=marg,
        )
        print(f"  {enc:13s} A_v={summary[enc]['A_v_ms']}  n_finite={len(fin):2d}  "
              f"mean|resid|={summary[enc]['mean_abs_residual_ms']} ms  "
              f"max|resid|={summary[enc]['max_abs_residual_ms']} ms  "
              f"collapses={coll}  margin-closed drugs={marg}")

    with open(os.path.join(HERE, "vc_myh7_w3_stress_test_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows: w.writerow(r)
    json.dump({"A0_ms": round(A0, 1), "healthy_mdp_mv": round(model._mdp0, 1),
               "encodings": {k: {"conductance": v[0], "handler": v[1]} for k, v in ENCODINGS.items()},
               "unmapped_remodelling": UNMAPPED,
               "healthy_collapse_x": healthy_collapse,
               "per_encoding": summary, "rows": rows},
              open(os.path.join(HERE, "vc_myh7_w3_stress_test_summary.json"), "w"), indent=2)
    print("\nwrote vc_myh7_w3_stress_test_results.csv + _summary.json")


if __name__ == "__main__":
    main()
