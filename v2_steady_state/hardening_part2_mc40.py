#!/usr/bin/env python3
"""Hardening Pass Part 2: Expand ODE Monte Carlo 5-fold inter-lab IC50 noise propagation
from N=15 to N=40 full 28-drug panels per regime across 8 workers for Kernik-2019 MC
and Paci-2020 4-ch (with native I_NaL), alongside N=500 algebraic draws (canonical mean Bnet).
Saves individual per-draw c-index arrays so Figure 2B plots exact distributions cleanly.
"""
import csv, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
TA1 = os.path.join(CV, '..', 'ta1_causal_prototype')
sys.path.insert(0, TA1)

AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')
PACI20_MMT = os.path.join(HERE, 'paci_2020.mmt')
OUT_DIR = os.path.join(HERE, 'day2_results')
CLS = {'Low': 0, 'Intermediate': 1, 'High': 2}
K_CONDS = {'g_Na':'ina.g_Na','g_CaL':'ical.p_CaL','g_Kr':'ikr.g_Kr','g_Ks':'iks.g_Ks','g_K1':'ik1.g_K1','g_to':'ito.g_to','g_f':'ifunny.g_f','g_CaT':'icat.g_CaT'}
P20_CONDS = {'g_Kr': 'ikr.g', 'g_CaL': 'ical.P_CaL', 'g_Na': 'ina.g', 'g_NaL': 'inal.g'}

_KM = _KMB = _KMI = _P20 = _P20B = _P20I = None

def _init_w():
    global _KM, _KMB, _KMI, _P20, _P20B, _P20I
    import myokit
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import load_model
    mk = load_model()
    _KMB = {k: float(mk.get(q).eval()) for k, q in K_CONDS.items()}
    _KM = myokit.Simulation(mk); _KMI = list(_KM.default_state())
    m20, _, _ = myokit.load(PACI20_MMT)
    _P20B = {k: float(m20.get(q).eval()) for k, q in P20_CONDS.items()}
    _P20 = myokit.Simulation(m20); _P20I = list(_P20.default_state())

def _extract_p20_apd(t, v):
    above = v > -30.0
    starts = np.where((~above[:-1]) & above[1:])[0]
    if len(starts) < 2:
        return float('nan'), bool(np.mean(v > -20.0) > 0.5)
    apds = []
    for i in range(len(starts) - 1):
        i0, i1 = max(0, int(starts[i]) - 50), int(starts[i + 1])
        ts, vs = t[i0:i1], v[i0:i1]
        vmax, vmin = float(vs.max()), float(vs.min())
        if vmax - vmin < 40.0: continue
        ipk = int(np.argmax(vs))
        iup = int(np.argmax(np.gradient(vs[:max(2, ipk + 1)], ts[:max(2, ipk + 1)])))
        vthr = vmax - 0.90 * (vmax - vmin)
        irep = next((j for j in range(ipk, len(vs)) if vs[j] <= vthr), len(vs) - 1)
        apds.append(float(ts[irep] - ts[iup]))
    return (float(np.mean(apds)) if apds else float('nan')), False

def _sim_w(task):
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import extract_biomarkers
    kind, key, sc, bmdp = task
    if kind == 'kernik':
        _KM.set_default_state(_KMI); _KM.reset()
        for k, q in K_CONDS.items(): _KM.set_constant(q, _KMB[k] * sc.get(k, 1.0))
        _KM.pre(600000.0)
        d = _KM.run(8000.0, log=['engine.time', 'membrane.V'], log_interval=0.2)
        t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
        bm = extract_biomarkers(t, v); a90, rf = float(bm['apd90']), bool(bm['repol_failure'])
    else:
        _P20.set_default_state(_P20I); _P20.reset()
        for k, q in P20_CONDS.items(): _P20.set_constant(q, _P20B[k] * sc.get(k, 1.0))
        try:
            _P20.pre(600000.0)
            d = _P20.run(12000.0, log=['engine.time', 'membrane.V'], log_interval=0.2)
            t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
            a90, rf = _extract_p20_apd(t, v)
        except Exception:
            return (kind, key), dict(state='quiescent', apd90=float('nan'))
    if not math.isnan(a90): st = 'beat'
    elif (float(np.mean(v)) > bmdp + 20.0) or rf: st = 'collapse'
    else: st = 'quiescent'
    return (kind, key), dict(state=st, apd90=a90)

def hill(c, ic, h): return 0.0 if (ic is None or ic <= 0 or c <= 0) else 1.0 / (1.0 + (ic / c) ** h)
def num(x):
    try: v = float(x); return v if v > 0 else None
    except: return None
def c_idx(s, y):
    pairs = [(i,j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    return float(np.mean([1.0 if s[i]>s[j] else (0.5 if s[i]==s[j] else 0.0) for i,j in pairs]))
def summ(xs):
    return dict(
        median=round(float(np.median(xs)), 4),
        q25=round(float(np.percentile(xs, 25)), 4),
        q75=round(float(np.percentile(xs, 75)), 4),
        p05=round(float(np.percentile(xs, 5)), 4),
        p95=round(float(np.percentile(xs, 95)), 4),
        draws=[round(float(x), 4) for x in xs],
    )

def main():
    t0 = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    y_all = np.array([CLS[d['tdp_class']] for d in drugs])
    bl_idx = [i for i, d in enumerate(drugs) if d['set'] == 'validation']
    y_bl = y_all[bl_idx]

    _init_w()
    _, bk = _sim_w(('kernik', 'base', {}, -75.6))
    _, bp = _sim_w(('paci20', 'base', {}, -74.9))
    ba_k, ba_p = bk['apd90'], bp['apd90']

    rng = np.random.default_rng(20261211)
    N_ALG = 500
    N_ODE = 40
    av4 = {}

    for reg, sig, desc in [
        ('fivefold_95span', math.log(5.0) / 3.92, '95% interval spans 5-fold (0.45x-2.24x, sigma_log10=0.178)'),
        ('fivefold_2sd', math.log(5.0) / 1.96, '95% interval spans 0.2x-5.0x (sigma_log10=0.357)'),
    ]:
        # Generate N_ALG draws; first N_ODE draws are shared across algebraic AND both ODE models (paired!)
        alg = {k: {'all28': [], 'blind16': []} for k in ('bnet4', 'bnet3', 'margin')}
        ode_tasks = []
        for draw in range(N_ALG):
            s4, s3, sm = [], [], []
            for d in drugs:
                dn = d['drug']; cm = float(d['cmax_free_nM'])
                ik = float(d['herg_wo_ic50_nM']) * math.exp(rng.normal(0, sig)); hk = float(d['herg_wo_h'])
                ic = num(d['ical_ic50_nM']); ic = ic * math.exp(rng.normal(0, sig)) if ic else None; hc = num(d['ical_h']) or 1.0
                in_ = num(d['ina_ic50_nM']); in_ = in_ * math.exp(rng.normal(0, sig)) if in_ else None; hn = num(d['ina_h']) or 1.0
                inl = num(d['inal_ic50_nM']); inl = inl * math.exp(rng.normal(0, sig)) if inl else None; hnl = num(d['inal_h']) or 1.0
                s4.append(float(np.mean([hill(m*cm,ik,hk)-hill(m*cm,ic,hc)-hill(m*cm,in_,hn)-hill(m*cm,inl,hnl) for m in (1,2,3,4)])))
                s3.append(float(np.mean([hill(m*cm,ik,hk)-hill(m*cm,ic,hc)-hill(m*cm,in_,hn) for m in (1,2,3,4)])))
                sm.append(-math.log10(ik / cm))
                if draw < N_ODE:
                    for m in (1,2,3,4):
                        c = m * cm
                        sc3 = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hc), 'g_Na': 1-hill(c,in_,hn)}
                        sc4 = dict(sc3); sc4['g_NaL'] = 1-hill(c,inl,hnl)
                        ode_tasks.append(('kernik', (draw, dn, m), sc3, -75.6))
                        ode_tasks.append(('paci20', (draw, dn, m), sc4, -74.9))
            for k, arr in [('bnet4', s4), ('bnet3', s3), ('margin', sm)]:
                alg[k]['all28'].append(c_idx(arr, y_all))
                alg[k]['blind16'].append(c_idx([arr[i] for i in bl_idx], y_bl))

        print(f'Regime {reg}: launching {len(ode_tasks)} ODE sims ({N_ODE} paired panels x 2 ODE models) on 6 workers...', flush=True)
        tr0 = time.time()
        ores = {}
        with ProcessPoolExecutor(max_workers=6, initializer=_init_w) as ex:
            for k, v in ex.map(_sim_w, ode_tasks, chunksize=24):
                ores[k] = v
        print(f'  Done {reg} ODEs in {time.time()-tr0:.1f}s', flush=True)

        ode_c = {m: {'all28': [], 'blind16': []} for m in ('kernik_mc', 'paci20_mc4')}
        for draw in range(N_ODE):
            for tag, kind, ba in [('kernik_mc', 'kernik', ba_k), ('paci20_mc4', 'paci20', ba_p)]:
                arr = []
                for d in drugs:
                    dn = d['drug']; vals = []
                    for m in (1,2,3,4):
                        r = ores[(kind, (draw, dn, m))]
                        if r['state'] == 'beat': vals.append((r['apd90'] - ba) / ba)
                        elif r['state'] == 'collapse': vals.append(2.0)
                        else: vals.append(0.0)
                    arr.append(max(vals))
                ode_c[tag]['all28'].append(c_idx(arr, y_all))
                ode_c[tag]['blind16'].append(c_idx([arr[i] for i in bl_idx], y_bl))

        av4[reg] = dict(
            desc=desc, n_alg=N_ALG, n_ode=N_ODE,
            bnet4=dict(all28={k:v for k,v in summ(alg['bnet4']['all28']).items() if k!='draws'}, blind16={k:v for k,v in summ(alg['bnet4']['blind16']).items() if k!='draws'}),
            bnet3=dict(all28={k:v for k,v in summ(alg['bnet3']['all28']).items() if k!='draws'}, blind16={k:v for k,v in summ(alg['bnet3']['blind16']).items() if k!='draws'}),
            margin=dict(all28={k:v for k,v in summ(alg['margin']['all28']).items() if k!='draws'}, blind16={k:v for k,v in summ(alg['margin']['blind16']).items() if k!='draws'}),
            kernik_mc=dict(all28=summ(ode_c['kernik_mc']['all28']), blind16=summ(ode_c['kernik_mc']['blind16'])),
            paci20_mc4=dict(all28=summ(ode_c['paci20_mc4']['all28']), blind16=summ(ode_c['paci20_mc4']['blind16'])),
        )
        print(f'  {reg} medians (all28): bnet4={av4[reg]["bnet4"]["all28"]["median"]} bnet3={av4[reg]["bnet3"]["all28"]["median"]} paci20={av4[reg]["paci20_mc4"]["all28"]["median"]} kernik={av4[reg]["kernik_mc"]["all28"]["median"]} margin={av4[reg]["margin"]["all28"]["median"]}', flush=True)

    json.dump(av4, open(os.path.join(OUT_DIR, 'avenue4_mc_noise.json'), 'w'), indent=2)
    print(f'Saved N=40 paired avenue4_mc_noise.json in {time.time()-t0:.1f}s!')

if __name__ == '__main__':
    main()
