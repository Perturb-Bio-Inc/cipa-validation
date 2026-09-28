#!/usr/bin/env python3
"""
Variant x drug susceptibility on the Kernik-2019 iPSC-CM model.

A question an adult-ventricular ORd model cannot answer: does the SAME drug carry a different
repolarization risk in a disease-variant background than in a healthy cell? This is the
variant x drug interaction, computed here in the electrophysiology model.

Method: reuse the CiPA harness. A "variant" is a baseline conductance change (a channelopathy
exemplar); drug block multiplies on top of it (effective g = variant_scale * (1 - block)).
For each of the 28 CiPA drugs we compute the repolarization-risk score (frozen metric from
the harness) in the healthy background and in each variant background, both measured against
that background's OWN drug-free baseline, and report where the variant moves a drug across the
safe/collapse line.

Variant exemplars (channelopathy conductance signatures):
  - LQT2 (KCNH2/hERG loss-of-function): reduced g_Kr. The cleanest low-reserve background.
  - LQT2-severe: stronger g_Kr reduction.
  - LQT1 (KCNQ1/IKs loss): reduced g_Ks. Included with the caveat that IKs is a weak lever at
    rest in Kernik (see identifiability work) so its resting effect is small without beta-tone.

NOTE ON PERTURB'S TIER-1 LINES: those are MYH7 sarcomeric-HCM variants, whose EP effect is
INDIRECT (remodeling -> altered conductances), not a direct channel change. This script is the
METHOD exemplar on channelopathy variants; applying it to MYH7 needs the transcriptomic ->
conductance bridge (the multimodal Tier-1 data), not a hand-set conductance. Framed honestly
in any downstream use.

Run: python variant_susceptibility.py
"""
import os, sys, csv, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cipa_validation_harness as H  # reuse load_drugs, hill_block, IPSCModel, extract_biomarkers

TA1 = os.path.join(HERE, "..", "ta1_causal_prototype")
sys.path.insert(0, TA1)
from ipsc_cm_ap_model import IPSCModel, extract_biomarkers  # noqa: E402

# Backgrounds chosen against the measured cliff: drug-free APD90 collapses between g_Kr 0.45
# (608 ms, beating) and g_Kr 0.40 (repolarization failure). So:
#   LQT2_mild (g_Kr 0.7, 476 ms) leaves real margin -> discriminates hERG-dominant drugs.
#   LQT2_mod  (g_Kr 0.5, 554 ms) sits near the cliff -> hair-trigger, reported as a stress case.
# g_Kr 0.3 is DROPPED: its drug-free baseline has already collapsed (uninterpretable).
VARIANTS = {
    "healthy":   {},
    "LQT2_mild": {"g_Kr": 0.7},
    "LQT2_mod":  {"g_Kr": 0.5},
    "LQT1":      {"g_Ks": 0.5},   # weak lever at rest (g_Ks low-sensitivity), kept as an honest control
}
CONCS = [1.0, 2.0, 3.0, 4.0]      # multiples of free Cmax


def background_baseline(bg):
    """Drug-free biomarkers for a variant background."""
    return IPSCModel(dict(bg)).biomarkers()


def drug_risk_in_bg(drug, bg, healthy_apd90, base_mdp):
    """Graded repolarization risk of a drug in a variant background.

    Returns (graded_risk, collapse_mult, max_prolong):
      graded_risk = max over 1-4x of fractional APD90 prolongation vs the HEALTHY drug-free
                    baseline (common reference, so the variant's own baseline burden is
                    included), with a repolarization collapse scored as COLLAPSE_RISK.
      collapse_mult = lowest Cmax multiple at which the cell tips into repolarization failure
                      (None if it never collapses within 1-4x). This is the collapse margin.
      max_prolong = largest fractional APD90 prolongation among the beating concentrations.
    """
    COLLAPSE_RISK = 1.5
    graded = -np.inf
    collapse_mult = None
    max_prolong = -np.inf
    for mult in CONCS:
        c = mult * drug["cmax"]
        scales = dict(bg)
        def put(ch, ic50, h):
            if ic50:
                scales[ch] = scales.get(ch, 1.0) * (1.0 - H.hill_block(c, ic50, h))
        put("g_Kr", drug["herg_ic50"], drug["herg_h"])
        put("g_CaL", drug["ical_ic50"], drug["ical_h"])
        put("g_Na", drug["ina_ic50"], drug["ina_h"])
        t, v = IPSCModel(scales).simulate()
        bm = extract_biomarkers(t, v)
        a90 = bm["apd90"]
        if not np.isnan(a90):
            r = (a90 - healthy_apd90) / healthy_apd90
            max_prolong = max(max_prolong, r)
        elif np.mean(v) > base_mdp + 20.0 or bm["repol_failure"]:
            r = COLLAPSE_RISK
            if collapse_mult is None:
                collapse_mult = mult
        else:
            r = 0.0
        graded = max(graded, r)
    return graded, collapse_mult, (None if max_prolong == -np.inf else max_prolong)


def band(risk):
    if risk >= 1.5:
        return "collapse"
    if risk >= 0.40:
        return "high-prolong"
    if risk >= 0.15:
        return "mod-prolong"
    return "safe"


def main():
    drugs = H.load_drugs()
    bg_base = {}
    for name, bg in VARIANTS.items():
        b = background_baseline(bg)
        bg_base[name] = b
        a = b["apd90"]
        print(f"background {name:10s}: APD90={'COLLAPSE' if np.isnan(a) else f'{a:.0f} ms':>10s}  "
              f"MDP={b['mdp']:.1f} mV")
    healthy_apd90 = bg_base["healthy"]["apd90"]
    print()

    rows = []
    for i, d in enumerate(drugs):
        rec = {"drug": d["drug"], "class": d["cls"]}
        for name, bg in VARIANTS.items():
            g, cm, mp = drug_risk_in_bg(d, bg, healthy_apd90, bg_base[name]["mdp"])
            rec[name] = round(float(g), 3)
            rec[name + "_band"] = band(g)
            rec[name + "_collapse_mult"] = cm      # lowest xCmax causing collapse, or None
        rows.append(rec)
        print(f"  [{i+1:2d}/28] {d['drug']:15s} {d['cls']:12s} "
              f"healthy={rec['healthy']:.2f}[{rec['healthy_band'][:4]}] "
              f"LQT2mild={rec['LQT2_mild']:.2f}[{rec['LQT2_mild_band'][:4]}] "
              f"LQT2mod={rec['LQT2_mod']:.2f}[{rec['LQT2_mod_band'][:4]}]")

    # ---- variant x drug interaction, on the discriminating mild background ----
    def crosses(rec, bg):
        return rec["healthy_band"] in ("safe", "mod-prolong") and rec[bg + "_band"] in ("high-prolong", "collapse")
    print("\n" + "=" * 72)
    print("VARIANT x DRUG INTERACTION (LQT2_mild, g_Kr 0.7 — the discriminating background)")
    hits = [r for r in rows if crosses(r, "LQT2_mild")]
    print(f"  {len(hits)} drug(s) safe/mild in healthy that become high-prolong/collapse in LQT2_mild:")
    for r in hits:
        cm = r["LQT2_mild_collapse_mult"]
        print(f"    {r['drug']:15s} ({r['class']:12s}) healthy {r['healthy']:+.2f}[{r['healthy_band']}] "
              f"-> LQT2_mild {r['LQT2_mild']:+.2f}[{r['LQT2_mild_band']}]"
              f"{'  collapse@%gxCmax' % cm if cm else ''}")

    # collapse-margin shift: drugs that never collapse in healthy but do in LQT2_mild within 4x
    shift = [r for r in rows if r["healthy_collapse_mult"] is None and r["LQT2_mild_collapse_mult"] is not None]
    print(f"\n  collapse-margin closes for {len(shift)} drug(s): no collapse in healthy up to 4x Cmax, "
          f"but collapse in LQT2_mild:")
    for r in sorted(shift, key=lambda x: x["LQT2_mild_collapse_mult"]):
        print(f"    {r['drug']:15s} ({r['class']:12s}) collapse @ {r['LQT2_mild_collapse_mult']:g}x Cmax in LQT2_mild")

    print(f"\n  LQT1 (g_Ks 0.5) control: mean |risk shift| vs healthy = "
          f"{np.mean([abs(r['LQT1']-r['healthy']) for r in rows]):.3f} "
          f"(expected small — g_Ks is a weak lever at rest; matches the identifiability finding)")

    cols = ["drug", "class"] + [k for name in VARIANTS for k in (name, name + "_band", name + "_collapse_mult")]
    with open(os.path.join(HERE, "variant_susceptibility_results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows: w.writerow(r)
    json.dump({"backgrounds": {k: {"apd90": (None if np.isnan(v["apd90"]) else round(v["apd90"], 1)),
                                    "mdp": round(v["mdp"], 1)} for k, v in bg_base.items()},
               "rows": rows}, open(os.path.join(HERE, "variant_susceptibility_summary.json"), "w"), indent=2)
    print("\nwrote variant_susceptibility_results.csv + summary.json")


if __name__ == "__main__":
    main()
