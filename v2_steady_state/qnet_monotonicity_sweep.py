#!/usr/bin/env python3
"""Archived pure I_Kr block qNet monotonicity sweep (1.25 Hz overdrive paced Kernik-2019, 600 s)
plus exact <0 ms vs <-5 ms CCB Blinova drug-mean shortening verification for 1.25 Hz paced Kernik.
"""
import csv, json, math, os, sys, numpy as np, myokit

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
TA1 = os.path.join(CV, '..', 'ta1_causal_prototype')
sys.path.insert(0, TA1)
from ipsc_cm_ap_model import load_model

CUR_VARS = ['ikr.i_Kr', 'iks.i_Ks', 'ik1.i_K1', 'ito.i_to', 'ical.i_CaL']
K_CONDS = {'g_Na': 'ina.g_Na', 'g_CaL': 'ical.p_CaL', 'g_Kr': 'ikr.g_Kr'}

def hill(c, ic, h):
    if ic is None or ic <= 0 or c <= 0: return 0.0
    return 1.0 / (1.0 + (ic / c) ** h)

def num(x):
    try: v = float(x); return v if v > 0 else None
    except: return None

def main():
    m = load_model()
    m.get('engine.pace').set_binding('pace')
    m.get('stimulus.amplitude').set_rhs(-5.0)
    proto = myokit.pacing.blocktrain(period=800.0, duration=5.0, offset=50.0)
    sim = myokit.Simulation(m, proto)
    init = list(sim.default_state())
    base_g = {k: float(m.get(q).eval()) for k, q in K_CONDS.items()}

    sweep = []
    for blk in (0.0, 0.2, 0.4, 0.5, 0.6, 0.75, 0.85, 0.92):
        sim.set_default_state(init); sim.reset()
        sim.set_constant('ikr.g_Kr', base_g['g_Kr'] * (1.0 - blk))
        sim.pre(600000.0)
        d = sim.run(3200.0, log=['engine.time', 'membrane.V'] + CUR_VARS, log_interval=0.1)
        t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
        mk = (t >= 850.0) & (t < 1650.0)
        ts, vs = t[mk], v[mk]
        parts = {c.split('.')[1]: round(float(np.trapezoid(np.asarray(d[c])[mk], ts) / 1000.0), 4) for c in CUR_VARS}
        q = round(sum(float(np.trapezoid(np.asarray(d[c])[mk], ts) / 1000.0) for c in CUR_VARS), 4)
        sweep.append(dict(block_pct=int(round(blk * 100)), vmin_mV=round(float(vs.min()), 1), vmax_mV=round(float(vs.max()), 1), qnet_C_per_F=q, parts=parts))

    # Check exact 1.25 Hz paced Kernik-2019 Blinova drug-mean dAPD90 for all 4 CCBs
    drugs = {r['drug']: r for r in csv.DictReader(open(os.path.join(HERE, 'audited_28drug_inputs.csv')))}
    # baseline paced APD90
    sim.set_default_state(init); sim.reset()
    for k, q in K_CONDS.items(): sim.set_constant(q, base_g[k])
    sim.pre(600000.0)
    d0 = sim.run(3200.0, log=['engine.time', 'membrane.V'], log_interval=0.1)
    t0, v0 = np.asarray(d0['engine.time']), np.asarray(d0['membrane.V'])
    def paced_apd(t, v):
        apds, mins = [], []
        for k in (1, 2):
            mk = (t >= 50.0 + k*800.0) & (t < 50.0 + (k+1)*800.0)
            ts, vs = t[mk], v[mk]; vmin, vmax = float(vs.min()), float(vs.max()); mins.append(vmin)
            if (vmax - vmin) >= 40.0 and vmin <= -54.8:
                vthr = vmax - 0.90*(vmax - vmin); ipk = int(np.argmax(vs)); iup = int(np.argmax(np.gradient(vs[:200], ts[:200])))
                irep = next((j for j in range(ipk, len(vs)) if vs[j] <= vthr), None)
                if irep is not None: apds.append(float(ts[irep] - ts[iup]))
        if len(apds) == 2: return 'beat', float(np.mean(apds))
        return ('collapse' if (float(np.mean(v)) > -54.8 or min(mins) > -54.8) else 'quiescent'), float('nan')
    _, ba = paced_apd(t0, v0)
    ccb_paced = {}
    for dn in ('verapamil', 'diltiazem', 'nifedipine', 'nitrendipine'):
        r = drugs[dn]
        ik, hk = float(r['herg_wo_ic50_nM']), float(r['herg_wo_h'])
        ic, hc = num(r['ical_ic50_nM']), num(r['ical_h']) or 1.0
        in_, hn = num(r['ina_ic50_nM']), num(r['ina_h']) or 1.0
        vals = []
        for ci in (1, 2, 3, 4):
            c = float(r[f'blinova_c{ci}_nM'])
            sim.set_default_state(init); sim.reset()
            sim.set_constant('ikr.g_Kr', base_g['g_Kr'] * (1 - hill(c, ik, hk)))
            sim.set_constant('ical.p_CaL', base_g['g_CaL'] * (1 - hill(c, ic, hc)))
            sim.set_constant('ina.g_Na', base_g['g_Na'] * (1 - hill(c, in_, hn)))
            sim.pre(600000.0)
            dd = sim.run(3200.0, log=['engine.time', 'membrane.V'], log_interval=0.1)
            st, a90 = paced_apd(np.asarray(dd['engine.time']), np.asarray(dd['membrane.V']))
            vals.append(round(a90 - ba, 2) if st == 'beat' else (round(2 * ba, 2) if st == 'collapse' else 0.0))
        ccb_paced[dn] = dict(per_dose_ms=vals, mean_ms=round(float(np.mean(vals)), 2), neg_lt0=bool(np.mean(vals) < 0), neg_lt_minus5=bool(np.mean(vals) < -5.0))

    # Paci-2020 native 6-current qNet sweep under 0%, 50%, 75% I_Kr block
    mp20, _, _ = myokit.load(os.path.join(HERE, 'paci_2020.mmt'))
    sp20 = myokit.Simulation(mp20); p20_init = list(sp20.default_state())
    p20_gkr0 = float(mp20.get('ikr.g').eval())
    p20_qvars = ['ikr.IKr', 'iks.IKs', 'ik1.IK1', 'ito.Ito', 'ical.ICaL', 'inal.INaL']
    p20_sweep = []
    from ipsc_cm_ap_model import extract_biomarkers
    for blk in (0.0, 0.5, 0.75):
        sp20.set_default_state(p20_init); sp20.reset()
        sp20.set_constant('ikr.g', p20_gkr0 * (1.0 - blk))
        sp20.pre(600000.0)
        dp = sp20.run(12000.0, log=['engine.time', 'membrane.V'] + p20_qvars, log_interval=0.2)
        tp, vp = np.asarray(dp['engine.time']), np.asarray(dp['membrane.V'])
        bmp = extract_biomarkers(tp, vp)
        ab = vp > -30.0; sts = np.where((~ab[:-1]) & ab[1:])[0]
        i0, i1 = int(sts[0]), int(sts[1])
        parts = {c.split('.')[1]: round(float(np.trapezoid(np.asarray(dp[c])[i0:i1], tp[i0:i1]) / 1000.0), 4) for c in p20_qvars}
        p20_sweep.append(dict(block_pct=int(round(blk*100)), apd90_ms=round(float(bmp['apd90']),1), cl_ms=round(float(bmp['cycle_length']),1), qnet_C_per_F=round(sum(parts.values()),4), parts=parts))

    out = dict(qnet_ikr_sweep_1p25Hz=sweep, paci2020_qnet_ikr_sweep=p20_sweep, paced_ccb_blinova=ccb_paced)
    out_p = os.path.join(HERE, 'day2_results', 'qnet_ikr_sweep.json')
    json.dump(out, open(out_p, 'w'), indent=2)
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
