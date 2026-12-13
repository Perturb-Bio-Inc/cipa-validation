#!/usr/bin/env python3
"""Unify Bnet definition strictly to mean_{m=1..4} across ALL tables, figures, and Monte Carlo noise.
Computes exact paired bootstrap p-values vs canonical mean-Bnet_4ch for all 10 Table 1 models
on both WO and MAN hERG tables, and updates bnet3/bnet4 in avenue4_mc_noise.json.
"""
import csv, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
TA1 = os.path.join(CV, '..', 'ta1_causal_prototype')
sys.path.insert(0, TA1)

AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')
PACI_CELLML = os.path.join(HERE, 'paci_2013_ventricular.cellml')
OUT_DIR = os.path.join(HERE, 'day2_results')
CLS = {'Low': 0, 'Intermediate': 1, 'High': 2}
CUR_VARS = ['ikr.i_Kr', 'iks.i_Ks', 'ik1.i_K1', 'ito.i_to', 'ical.i_CaL']
K_CONDS = {'g_Na':'ina.g_Na','g_CaL':'ical.p_CaL','g_Kr':'ikr.g_Kr','g_Ks':'iks.g_Ks','g_K1':'ik1.g_K1','g_to':'ito.g_to','g_f':'ifunny.g_f','g_CaT':'icat.g_CaT'}
P_CONDS = {'g_Kr':'i_Kr.g_Kr','g_CaL':'i_CaL.g_CaL','g_Na':'i_Na.g_Na'}

_KS = _KSB = _KSI = _KP = _KPB = _KPI = _PM = _PMB = _PMI = None

def _init_all():
    global _KS, _KSB, _KSI, _KP, _KPB, _KPI, _PM, _PMB, _PMI
    import myokit
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import load_model
    m1 = load_model()
    _KSB = {k: float(m1.get(q).eval()) for k, q in K_CONDS.items()}
    _KS = myokit.Simulation(m1); _KSI = list(_KS.default_state())
    m2 = load_model(); m2.get('engine.pace').set_binding('pace'); m2.get('stimulus.amplitude').set_rhs(-5.0)
    _KPB = {k: float(m2.get(q).eval()) for k, q in K_CONDS.items()}
    _KP = myokit.Simulation(m2, myokit.pacing.blocktrain(period=800.0, duration=5.0, offset=50.0))
    _KPI = list(_KP.default_state())
    mp = myokit.formats.importer('cellml').model(PACI_CELLML)
    _PMB = {k: float(mp.get(q).eval()) for k, q in P_CONDS.items()}
    _PM = myokit.Simulation(mp); _PM.set_constant('stim_mode.stim_flag', 0.0)
    _PMI = list(_PM.default_state())

def _run_task(task):
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import extract_biomarkers
    kind, key, sc, bmdp = task
    if kind == 'ksp':
        _KS.set_default_state(_KSI); _KS.reset()
        for k, q in K_CONDS.items(): _KS.set_constant(q, _KSB[k] * sc.get(k, 1.0))
        _KS.pre(600000.0)
        d = _KS.run(8000.0, log=['engine.time', 'membrane.V'] + CUR_VARS, log_interval=0.1)
        t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
        bm = extract_biomarkers(t, v); a90 = float(bm['apd90']); qnet = float('nan')
        if not math.isnan(a90):
            st = 'beat'
            dvdt = np.gradient(v, t); ab = dvdt > 10.0; starts = np.where((~ab[:-1]) & ab[1:])[0]
            if len(starts) >= 2:
                i0, i1 = int(starts[0]), int(starts[1])
                qnet = sum(float(np.trapezoid(np.asarray(d[c])[i0:i1], t[i0:i1]) / 1000.0) for c in CUR_VARS)
        elif (float(np.mean(v)) > bmdp + 20.0) or bool(bm['repol_failure']):
            st = 'collapse'
        else:
            st = 'quiescent'
        return (kind, key), dict(state=st, apd90=a90, qnet=qnet)
    elif kind == 'kpc':
        _KP.set_default_state(_KPI); _KP.reset()
        for k, q in K_CONDS.items(): _KP.set_constant(q, _KPB[k] * sc.get(k, 1.0))
        _KP.pre(600000.0)
        d = _KP.run(3200.0, log=['engine.time', 'membrane.V'] + CUR_VARS, log_interval=0.1)
        t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
        apds, qnets, mins = [], [], []
        for k in (1, 2):
            mk = (t >= 50.0 + k*800.0) & (t < 50.0 + (k+1)*800.0)
            ts, vs = t[mk], v[mk]; vmin, vmax = float(vs.min()), float(vs.max()); mins.append(vmin)
            qnets.append(sum(float(np.trapezoid(np.asarray(d[c])[mk], ts) / 1000.0) for c in CUR_VARS))
            if (vmax - vmin) >= 40.0 and vmin <= bmdp + 20.0:
                vthr = vmax - 0.90*(vmax - vmin); ipk = int(np.argmax(vs)); iup = int(np.argmax(np.gradient(vs[:200], ts[:200])))
                irep = next((j for j in range(ipk, len(vs)) if vs[j] <= vthr), None)
                if irep is not None: apds.append(float(ts[irep] - ts[iup]))
        if len(apds) == 2: st, a90 = 'beat', float(np.mean(apds))
        elif (float(np.mean(v)) > bmdp + 20.0) or (min(mins) > bmdp + 20.0): st, a90 = 'collapse', float('nan')
        else: st, a90 = 'quiescent', float('nan')
        return (kind, key), dict(state=st, apd90=a90, qnet=float(np.mean(qnets)))
    else: # paci
        _PM.set_default_state(_PMI); _PM.reset(); _PM.set_constant('stim_mode.stim_flag', 0.0)
        for k, q in P_CONDS.items(): _PM.set_constant(q, _PMB[k] * sc.get(k, 1.0))
        _PM.pre(600.0)
        d = _PM.run(12.0, log=['environment.time', 'Membrane.Vm'], log_interval=0.0005)
        t = np.asarray(d['environment.time']) * 1000.0; v = np.asarray(d['Membrane.Vm']) * 1000.0
        bm = extract_biomarkers(t, v); a90 = float(bm['apd90'])
        if not math.isnan(a90): st = 'beat'
        elif (float(np.mean(v)) > bmdp + 20.0) or bool(bm['repol_failure']): st = 'collapse'
        else: st = 'quiescent'
        return (kind, key), dict(state=st, apd90=a90)

def hill(c, ic, h): return 0.0 if (ic is None or ic <= 0 or c <= 0) else 1.0 / (1.0 + (ic / c) ** h)
def num(x):
    try: v = float(x); return v if v > 0 else None
    except: return None
def c_idx(s, y):
    pairs = [(i,j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    return float(np.mean([1.0 if s[i]>s[j] else (0.5 if s[i]==s[j] else 0.0) for i,j in pairs]))
def pboot(s1, s2, y, nb=10000, seed=123):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(s1, float), np.asarray(s2, float); n = len(y); diffs = []
    for _ in range(nb):
        idx = rng.integers(0, n, n); yi = y[idx]
        if len(set(yi)) < 2: continue
        diffs.append(c_idx(a[idx], yi) - c_idx(b[idx], yi))
    diffs = np.asarray(diffs)
    return round(min(1.0, float(2.0 * min(np.mean(diffs >= 0), np.mean(diffs <= 0)))), 4)
def fit_first(s, y):
    cand = np.unique(s)
    mids = [-np.inf] + [float((cand[i]+cand[i+1])/2) for i in range(len(cand)-1)]
    cuts = sorted(set(mids + [float(c) for c in cand]))
    ba, best = -1.0, (0.0, 0.0)
    for i in range(len(cuts)):
        for j in range(i, len(cuts)):
            lo, hi = cuts[i], cuts[j]
            pr = np.where(s <= lo, 0, np.where(s <= hi, 1, 2))
            acc = float(np.mean(pr == y))
            if acc > ba: ba, best = acc, (lo, hi)
    return best

def main():
    t0 = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    y_all = np.array([CLS[d['tdp_class']] for d in drugs])
    bl_idx = [i for i, d in enumerate(drugs) if d['set'] == 'validation']
    tr_idx = [i for i, d in enumerate(drugs) if d['set'] == 'training']
    y_bl = y_all[bl_idx]
    ver_idx = [i for i, d in enumerate(drugs) if d['drug'] == 'verapamil'][0]

    # 1. Update Avenue 4 algebraic Monte Carlo with canonical mean_{1..4x} Bnet
    av4_p = os.path.join(OUT_DIR, 'avenue4_mc_noise.json')
    av4 = json.load(open(av4_p))
    rng = np.random.default_rng(20261210)
    def summ(xs):
        return dict(median=round(float(np.median(xs)),4), q25=round(float(np.percentile(xs,25)),4),
                    q75=round(float(np.percentile(xs,75)),4), p05=round(float(np.percentile(xs,5)),4), p95=round(float(np.percentile(xs,95)),4))
    for reg, sig in [('fivefold_95span', math.log(5.0)/3.92), ('fivefold_2sd', math.log(5.0)/1.96)]:
        b4a, b4b, b3a, b3b, mga, mgb = [], [], [], [], [], []
        for _ in range(500):
            s4, s3, sm = [], [], []
            for d in drugs:
                cm = float(d['cmax_free_nM'])
                ik = float(d['herg_wo_ic50_nM']) * math.exp(rng.normal(0, sig)); hk = float(d['herg_wo_h'])
                ic = num(d['ical_ic50_nM']); ic = ic * math.exp(rng.normal(0, sig)) if ic else None; hc = num(d['ical_h']) or 1.0
                in_ = num(d['ina_ic50_nM']); in_ = in_ * math.exp(rng.normal(0, sig)) if in_ else None; hn = num(d['ina_h']) or 1.0
                inl = num(d['inal_ic50_nM']); inl = inl * math.exp(rng.normal(0, sig)) if inl else None; hnl = num(d['inal_h']) or 1.0
                s4.append(float(np.mean([hill(m*cm,ik,hk)-hill(m*cm,ic,hc)-hill(m*cm,in_,hn)-hill(m*cm,inl,hnl) for m in (1,2,3,4)])))
                s3.append(float(np.mean([hill(m*cm,ik,hk)-hill(m*cm,ic,hc)-hill(m*cm,in_,hn) for m in (1,2,3,4)])))
                sm.append(-math.log10(ik / cm))
            b4a.append(c_idx(s4, y_all)); b4b.append(c_idx([s4[i] for i in bl_idx], y_bl))
            b3a.append(c_idx(s3, y_all)); b3b.append(c_idx([s3[i] for i in bl_idx], y_bl))
            mga.append(c_idx(sm, y_all)); mgb.append(c_idx([sm[i] for i in bl_idx], y_bl))
        av4[reg]['bnet4'] = dict(all28=summ(b4a), blind16=summ(b4b))
        av4[reg]['bnet3'] = dict(all28=summ(b3a), blind16=summ(b3b))
        av4[reg]['margin'] = dict(all28=summ(mga), blind16=summ(mgb))
    json.dump(av4, open(av4_p, 'w'), indent=2)
    print('Updated avenue4_mc_noise.json with canonical mean Bnet:', json.dumps({r: {k: av4[r][k]['all28']['median'] for k in ('bnet4','bnet3','kernik_mc','margin')} for r in av4}), flush=True)

    # 2. Recompute exact Table 1 scores + paired p-values vs canonical mean Bnet_4ch on 4 workers
    _init_all()
    _, b_ksp = _run_task(('ksp', 'base', {}, -75.6))
    _, b_kpc = _run_task(('kpc', 'base', {}, -74.8))
    _, b_pm = _run_task(('paci', 'base', {}, -76.7))
    tasks = []
    for htag, hc, hhc in [('WO', 'herg_wo_ic50_nM', 'herg_wo_h'), ('MAN', 'herg_man_ic50_nM', 'herg_man_h')]:
        for d in drugs:
            dn = d['drug']; cm = float(d['cmax_free_nM'])
            ik, hk = float(d[hc]), float(d[hhc])
            ic, hcc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            for m in (1, 2, 3, 4):
                c = m * cm
                sc_mc = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hcc), 'g_Na': 1-hill(c,in_,hn)}
                sc_kr = {'g_Kr': 1-hill(c,ik,hk)}
                tasks.append(('ksp', (htag, 'mc', dn, m), sc_mc, -75.6))
                tasks.append(('ksp', (htag, 'gkr', dn, m), sc_kr, -75.6))
                tasks.append(('kpc', (htag, 'mc', dn, m), sc_mc, -74.8))
                tasks.append(('paci', (htag, 'mc', dn, m), sc_mc, -76.7))
                tasks.append(('paci', (htag, 'gkr', dn, m), sc_kr, -76.7))
    res = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_all) as ex:
        for k, v in ex.map(_run_task, tasks, chunksize=12):
            res[k] = v

    out = {}
    for htag, hc, hhc in [('WO', 'herg_wo_ic50_nM', 'herg_wo_h'), ('MAN', 'herg_man_ic50_nM', 'herg_man_h')]:
        sc = {k: [] for k in ('Bnet_4ch','Bnet_3ch','Paci_MC','Paci_gKr','Kernik_MC','Kernik_gKr','Kernik_Paced','Plain_Margin','Kernik_qNet_spont','Kernik_qNet_paced')}
        for d in drugs:
            dn = d['drug']; cm = float(d['cmax_free_nM'])
            ik, hk = float(d[hc]), float(d[hhc])
            ic, hcc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            inl, hnl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
            sc['Bnet_4ch'].append(float(np.mean([hill(m*cm,ik,hk)-hill(m*cm,ic,hcc)-hill(m*cm,in_,hn)-hill(m*cm,inl,hnl) for m in (1,2,3,4)])))
            sc['Bnet_3ch'].append(float(np.mean([hill(m*cm,ik,hk)-hill(m*cm,ic,hcc)-hill(m*cm,in_,hn) for m in (1,2,3,4)])))
            sc['Plain_Margin'].append(-math.log10(ik / cm))
            def rk(r, ba): return (r['apd90']-ba)/ba if r['state']=='beat' else (2.0 if r['state']=='collapse' else 0.0)
            sc['Kernik_MC'].append(max(rk(res[('ksp',(htag,'mc',dn,m))], b_ksp['apd90']) for m in (1,2,3,4)))
            sc['Kernik_gKr'].append(max(rk(res[('ksp',(htag,'gkr',dn,m))], b_ksp['apd90']) for m in (1,2,3,4)))
            sc['Kernik_Paced'].append(max(rk(res[('kpc',(htag,'mc',dn,m))], b_kpc['apd90']) for m in (1,2,3,4)))
            sc['Paci_MC'].append(max(rk(res[('paci',(htag,'mc',dn,m))], b_pm['apd90']) for m in (1,2,3,4)))
            sc['Paci_gKr'].append(max(rk(res[('paci',(htag,'gkr',dn,m))], b_pm['apd90']) for m in (1,2,3,4)))
            sc['Kernik_qNet_spont'].append(max(1.0 if res[('ksp',(htag,'mc',dn,m))]['state']=='collapse' else (-res[('ksp',(htag,'mc',dn,m))]['qnet'] if res[('ksp',(htag,'mc',dn,m))]['state']=='beat' else -b_ksp['qnet']) for m in (1,2,3,4)))
            sc['Kernik_qNet_paced'].append(max(1.0 if res[('kpc',(htag,'mc',dn,m))]['state']=='collapse' else (-res[('kpc',(htag,'mc',dn,m))]['qnet'] if res[('kpc',(htag,'mc',dn,m))]['state']=='beat' else -b_kpc['qnet']) for m in (1,2,3,4)))
        tab = {}
        for k, arr in sc.items():
            a = np.asarray(arr, float)
            lo, hi = fit_first(a[tr_idx], y_all[tr_idx])
            vc = 'Low' if a[ver_idx] <= lo else ('Intermediate' if a[ver_idx] <= hi else 'High')
            tab[k] = dict(
                c_all28=round(c_idx(a, y_all), 4),
                c_blind16=round(c_idx(a[bl_idx], y_bl), 4),
                p_vs_bnet4_all28=pboot(a, sc['Bnet_4ch'], y_all) if k != 'Bnet_4ch' else None,
                p_vs_bnet4_blind16=pboot(a[bl_idx], [sc['Bnet_4ch'][i] for i in bl_idx], y_bl) if k != 'Bnet_4ch' else None,
                verapamil_call=vc,
            )
        out[htag] = tab
    json.dump(out, open(os.path.join(OUT_DIR, 'table1_canonical_pvals.json'), 'w'), indent=2)
    print(f'Done in {time.time()-t0:.1f}s:\n' + json.dumps(out, indent=2), flush=True)

if __name__ == '__main__':
    main()
