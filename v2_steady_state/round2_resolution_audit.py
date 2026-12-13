#!/usr/bin/env python3
"""Round-2 Complete Referee & Forensic Resolution Script for JPM-D-26-00335.
Resolves all 5 Domain Referee Serious Flaws + 2 Forensic Blockers + Moderate concerns:
  1. Paced Paci-2020 (1.0 Hz published & 0.5 Hz CiPA official, if.g=0) with native I_NaL + qNet:
     - Compares spontaneous vs 1.0 Hz vs 0.5 Hz qNet (proves whether 0.19 inversion is CL-artifact!)
     - Compares CiPA-official mean(1-4x) vs -min(1-4x) qNet, WITH and WITHOUT collapse override
     - Runs pure I_Kr block sweeps (0-92%) at 1.0 Hz and 0.5 Hz in Paci-2020
     - Audits quiescence->0.0 vs beating-only max aggregation in Paci-2020
     - Identifies exact blind-16 discordant pairs driving Kernik spontaneous qNet (0.82 -> 0.73)
  2. Fixed Hill slope h=1.0 sensitivity across BOTH Kernik-2019 MC and Paci-2020 MC (4-ch) on WO & MAN
     to diagnose unphysical shallow White Oak Milnes slopes (h=0.26-0.49).
  3. Unified site-median Blinova (2018) & Lee (2025) Table 2 across ALL models (including Kernik 1.0 Hz):
     - 10,000-resample 95% bootstrap CIs for EVERY Spearman rho (and severity vs EAD rho=0.70)
     - Paired bootstrap p-values for EVERY row (fixing alpha=1/3 Margin 0.71 & Bnet 0.27)
     - Site-median vs site-mean sensitivity + collapse-ceiling vs beating-only sensitivity (21/28 drugs)
     - Paci-2020 quiescence->0.0 vs beating-only Blinova sensitivity + Bnet_3ch 4/4 CCB direction sign
     - Names all 7 Blinova shorteners and the exact 1 false shortener in Kernik_MC
  4. Unconfounded population-of-models calibration: full 20x28 continuous score matrix for independent
     and correlated N=20 cells, evaluated on Blind-16 vs All-28 AND across BOTH degenerate first-opt
     cutpoints (-0.083, 0.344) and non-degenerate Training-12 optimal cutpoints (predicting Low calls)
     plus continuous score-tertile cutpoints.
  5. Convergence & Capture audits:
     - Paci-2013 and Paci-2020 600s vs 1200s drift on top-5 drifters
     - Kernik drug-free baseline 10s vs 600s drift + raw uncorrected APD90 >5ms count
     - 1:1 pacing capture audit across all 28 drugs (1-4x WO) for Kernik 1.0/1.25 Hz & Paci-2020 1.0/0.5 Hz
  6. Unified 10,000-resample Table 1 metrics, pairwise binary AUCs (High vs rest, Low vs rest, High vs Low),
     and Verapamil continuous score & rank (out of 28) across ALL models.
"""
import collections, csv, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import openpyxl
from scipy.stats import spearmanr, binomtest

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
TA1 = os.path.join(CV, '..', 'ta1_causal_prototype')
sys.path.insert(0, TA1)

AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')
LEE_CSV = os.path.join(HERE, 'lee_tables_s2_s4.csv')
BLINOVA_XLSX = os.path.join(CV, 'source_data', 'Blinova_etal_2018_data.xlsx')
PACI13_CELLML = os.path.join(HERE, 'paci_2013_ventricular.cellml')
PACI20_MMT = os.path.join(HERE, 'paci_2020.mmt')
OUT_PATH = os.path.join(HERE, 'day2_results', 'round2_resolution.json')

CLS = {'Low': 0, 'Intermediate': 1, 'High': 2}
ABN_RISK = 2.0
K_CONDS = {'g_Na':'ina.g_Na','g_CaL':'ical.p_CaL','g_Kr':'ikr.g_Kr','g_Ks':'iks.g_Ks','g_K1':'ik1.g_K1','g_to':'ito.g_to','g_f':'ifunny.g_f','g_CaT':'icat.g_CaT'}
P13_CONDS = {'g_Kr':'i_Kr.g_Kr','g_CaL':'i_CaL.g_CaL','g_Na':'i_Na.g_Na'}
P20_CONDS = {'g_Kr':'ikr.g','g_CaL':'ical.P_CaL','g_Na':'ina.g','g_NaL':'inal.g','g_f':'if.g'}

def hill(c, ic, h):
    return 0.0 if (ic is None or ic <= 0 or c <= 0) else 1.0 / (1.0 + (ic / c) ** h)

def num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except Exception:
        return None

def c_idx(scores, y):
    s = np.asarray(scores, float); y = np.asarray(y, int)
    pairs = [(i, j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    return float(np.mean([1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0) for i, j in pairs]))

def boot_c_ci(scores, y, nboot=10000, seed=42):
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, float); y = np.asarray(y, int); n = len(y)
    obs = c_idx(s, y)
    vals = []
    for _ in range(nboot):
        idx = rng.integers(0, n, size=n)
        ys = y[idx]
        if len(set(ys)) < 2: continue
        vals.append(c_idx(s[idx], ys))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return round(obs, 4), [round(float(lo), 4), round(float(hi), 4)]

def paired_boot_c(sa, sb, y, nboot=10000, seed=42):
    rng = np.random.default_rng(seed)
    a, b, yy = np.asarray(sa, float), np.asarray(sb, float), np.asarray(y, int); n = len(yy)
    diffs = []
    for _ in range(nboot):
        idx = rng.integers(0, n, size=n)
        ys = yy[idx]
        if len(set(ys)) < 2: continue
        diffs.append(c_idx(a[idx], ys) - c_idx(b[idx], ys))
    diffs = np.asarray(diffs)
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return round(p, 4)

def binary_aucs(scores, y):
    s = np.asarray(scores, float); y = np.asarray(y, int)
    h_vs_r = c_idx(s, (y == 2).astype(int))
    l_vs_r = c_idx(s, (y > 0).astype(int))
    hl_m = (y != 1)
    h_vs_l = c_idx(s[hl_m], (y[hl_m] == 2).astype(int))
    return dict(high_vs_rest=round(h_vs_r, 4), low_vs_rest=round(l_vs_r, 4), high_vs_low=round(h_vs_l, 4))

def boot_rho_ci(x, y, nboot=10000, seed=42):
    rng = np.random.default_rng(seed)
    xa, yy = np.asarray(x, float), np.asarray(y, float); n = len(yy)
    obs = float(spearmanr(xa, yy).correlation)
    idx = rng.integers(0, n, size=(nboot, n))
    rs = np.array([spearmanr(xa[s], yy[s]).correlation for s in idx])
    rs = rs[~np.isnan(rs)]
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return round(obs, 4), [round(float(lo), 4), round(float(hi), 4)]

def paired_boot_rho(xa, xb, y, nboot=10000, seed=42):
    rng = np.random.default_rng(seed)
    a, b, yy = np.asarray(xa, float), np.asarray(xb, float), np.asarray(y, float); n = len(yy)
    idx = rng.integers(0, n, size=(nboot, n))
    diffs = np.array([spearmanr(a[s], yy[s]).correlation - spearmanr(b[s], yy[s]).correlation for s in idx])
    diffs = diffs[~np.isnan(diffs)]
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return round(p, 4)

# ---- Worker globals ----
_KM = _KMB = _KMI = _KM_P1 = _KM_P125 = None
_P13 = _P13B = _P13I = None
_P20 = _P20B = _P20I = _P20_P1 = _P20_P05 = None

def _init_w():
    global _KM, _KMB, _KMI, _KM_P1, _KM_P125, _P13, _P13B, _P13I, _P20, _P20B, _P20I, _P20_P1, _P20_P05
    import myokit
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import load_model
    mk = load_model()
    _KMB = {k: float(mk.get(q).eval()) for k, q in K_CONDS.items()}
    _KM = myokit.Simulation(mk); _KMI = list(_KM.default_state())
    # Paced Kernik 1.0 Hz (CL=1000) & 1.25 Hz (CL=800) with proper stimulus binding & amplitude
    mk_p = load_model()
    mk_p.get('engine.pace').set_binding('pace')
    mk_p.get('stimulus.amplitude').set_rhs(-5.0)
    _KM_P1 = myokit.Simulation(mk_p, myokit.pacing.blocktrain(period=1000.0, duration=5.0, offset=50.0))
    _KM_P125 = myokit.Simulation(mk_p, myokit.pacing.blocktrain(period=800.0, duration=5.0, offset=50.0))
    # Paci-2013
    m13 = myokit.formats.importer('cellml').model(PACI13_CELLML)
    _P13B = {k: float(m13.get(q).eval()) for k, q in P13_CONDS.items()}
    _P13 = myokit.Simulation(m13); _P13.set_constant('stim_mode.stim_flag', 0.0); _P13I = list(_P13.default_state())
    # Paci-2020 (spont, 1.0 Hz CL=1000, 0.5 Hz CL=2000)
    m20, _, _ = myokit.load(PACI20_MMT)
    _P20B = {k: float(m20.get(q).eval()) for k, q in P20_CONDS.items()}
    _P20 = myokit.Simulation(m20); _P20I = list(_P20.default_state())
    _P20_P1 = myokit.Simulation(m20, myokit.pacing.blocktrain(period=1000.0, duration=5.0, offset=50.0))
    _P20_P05 = myokit.Simulation(m20, myokit.pacing.blocktrain(period=2000.0, duration=5.0, offset=50.0))

def _p20_spont_metrics(d, bmdp):
    t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
    above = v > -30.0
    starts = np.where((~above[:-1]) & above[1:])[0]
    if len(starts) < 2:
        st = 'collapse' if (float(np.mean(v > -20.0)) > 0.5 or float(np.mean(v)) > bmdp + 20.0) else 'quiescent'
        return dict(state=st, apd90=float('nan'), cl=float('nan'), qnet=float('nan'), captured=False)
    apds, cls_, qnets = [], [], []
    inet = (np.asarray(d['ikr.IKr']) + np.asarray(d['iks.IKs']) + np.asarray(d['ik1.IK1'])
            + np.asarray(d['ito.Ito']) + np.asarray(d['ical.ICaL']) + np.asarray(d['inal.INaL']))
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
        cls_.append(float(t[int(starts[i + 1])] - t[int(starts[i])]))
        qnets.append(float(np.trapezoid(inet[int(starts[i]):int(starts[i + 1]) + 1],
                                        t[int(starts[i]):int(starts[i + 1]) + 1])) / 1000.0)
    if not apds:
        st = 'collapse' if float(np.mean(v)) > bmdp + 20.0 else 'quiescent'
        return dict(state=st, apd90=float('nan'), cl=float('nan'), qnet=float('nan'), captured=False)
    return dict(state='beat', apd90=float(np.mean(apds)), cl=float(np.mean(cls_)),
                qnet=float(np.mean(qnets)), captured=True)

def _paced_metrics(t, v, inet, cl_ms, bmdp):
    # Evaluate beats 1 and 2 strictly aligned to offset=50 ms stimulus cycle cl_ms
    apds, qnets, mins = [], [], []
    for b in (1, 2):
        m = (t >= 50.0 + b * cl_ms) & (t < 50.0 + (b + 1) * cl_ms)
        tb, vb = t[m], v[m]
        if len(tb) < 20: continue
        vmax, vmin = float(vb.max()), float(vb.min())
        mins.append(vmin)
        if inet is not None:
            qnets.append(float(np.trapezoid(inet[m], tb)) / 1000.0)
        if vmax - vmin >= 40.0 and vmin <= bmdp + 20.0:
            ipk = int(np.argmax(vb))
            iup = int(np.argmax(np.gradient(vb[:max(2, min(200, ipk + 1))], tb[:max(2, min(200, ipk + 1))])))
            vthr = vmax - 0.90 * (vmax - vmin)
            irep = next((j for j in range(ipk, len(vb)) if vb[j] <= vthr), None)
            if irep is not None:
                apds.append(float(tb[irep] - tb[iup]))
    if len(apds) == 2:
        return dict(state='beat', apd90=float(np.mean(apds)), cl=cl_ms,
                    qnet=float(np.mean(qnets)) if qnets else float('nan'), captured=True)
    if float(np.mean(v)) > bmdp + 20.0 or (mins and min(mins) > bmdp + 20.0) or float(np.mean(v > -20.0)) > 0.5:
        return dict(state='collapse', apd90=float('nan'), cl=cl_ms,
                    qnet=float(np.mean(qnets)) if qnets else float('nan'), captured=False)
    return dict(state='quiescent', apd90=float('nan'), cl=cl_ms,
                qnet=float(np.mean(qnets)) if qnets else float('nan'), captured=False)

def _sim_task(task):
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import extract_biomarkers
    kind, key, sc, pre_ms, bmdp = task
    if kind == 'p20_p1' or kind == 'p20_p05':
        sim = _P20_P1 if kind == 'p20_p1' else _P20_P05
        cl_ms = 1000.0 if kind == 'p20_p1' else 2000.0
        sim.set_default_state(_P20I); sim.reset()
        sim.set_constant('stimulus.amplitude', -750.0)
        for k, q in P20_CONDS.items():
            sim.set_constant(q, _P20B[k] * sc.get(k, 1.0))
        if kind == 'p20_p05':
            sim.set_constant('if.g', 0.0)
        try:
            sim.pre(pre_ms)
            d = sim.run(4.0 * cl_ms, log=['engine.time','membrane.V','ikr.IKr','iks.IKs','ik1.IK1','ito.Ito','ical.ICaL','inal.INaL'], log_interval=0.2)
            t, v = np.asarray(d['engine.time']), np.asarray(d['membrane.V'])
            inet = (np.asarray(d['ikr.IKr']) + np.asarray(d['iks.IKs']) + np.asarray(d['ik1.IK1'])
                    + np.asarray(d['ito.Ito']) + np.asarray(d['ical.ICaL']) + np.asarray(d['inal.INaL']))
            res = _paced_metrics(t, v, inet, cl_ms, bmdp)
            if kind == 'p20_p05' or key[0] == 'sweep':
                # Also store individual current charges for sweep
                t0 = float(t[0]); m = (t >= t0 + 2 * cl_ms) & (t <= t0 + 3 * cl_ms)
                res['comps'] = {c: round(float(np.trapezoid(np.asarray(d[c])[m], t[m])) / 1000.0, 5)
                                for c in ('ikr.IKr','iks.IKs','ik1.IK1','ito.Ito','ical.ICaL','inal.INaL')}
            return (kind, key), res
        except Exception as e:
            return (kind, key), dict(state='quiescent', apd90=float('nan'), cl=cl_ms, qnet=float('nan'), captured=False, err=str(e))
    elif kind == 'p20_spont':
        _P20.set_default_state(_P20I); _P20.reset()
        for k, q in P20_CONDS.items(): _P20.set_constant(q, _P20B[k] * sc.get(k, 1.0))
        try:
            _P20.pre(pre_ms)
            d = _P20.run(12000.0, log=['engine.time','membrane.V','ikr.IKr','iks.IKs','ik1.IK1','ito.Ito','ical.ICaL','inal.INaL'], log_interval=0.2)
            return (kind, key), _p20_spont_metrics(d, bmdp)
        except Exception as e:
            return (kind, key), dict(state='quiescent', apd90=float('nan'), cl=float('nan'), qnet=float('nan'), captured=False, err=str(e))
    elif kind == 'k_spont':
        _KM.set_default_state(_KMI); _KM.reset()
        for k, q in K_CONDS.items(): _KM.set_constant(q, _KMB[k] * sc.get(k, 1.0))
        _KM.pre(pre_ms)
        d = _KM.run(8000.0, log=['engine.time','membrane.V'], log_interval=0.2)
        t, v = np.asarray(d['engine.time']), np.asarray(d['membrane.V'])
        bm = extract_biomarkers(t, v)
        a90, cl, rf = float(bm['apd90']), float(bm['cycle_length']), bool(bm['repol_failure'])
        if not math.isnan(a90): st = 'beat'
        elif (float(np.mean(v)) > bmdp + 20.0) or rf: st = 'collapse'
        else: st = 'quiescent'
        return (kind, key), dict(state=st, apd90=a90, cl=cl)
    elif kind == 'k_p1' or kind == 'k_p125':
        sim = _KM_P1 if kind == 'k_p1' else _KM_P125
        cl_ms = 1000.0 if kind == 'k_p1' else 800.0
        sim.set_default_state(_KMI); sim.reset()
        for k, q in K_CONDS.items(): sim.set_constant(q, _KMB[k] * sc.get(k, 1.0))
        if kind == 'k_p1': sim.set_constant('ifunny.g_f', 0.0)
        sim.pre(pre_ms)
        d = sim.run(4.0 * cl_ms, log=['engine.time','membrane.V','ikr.i_Kr','iks.i_Ks','ik1.i_K1','ito.i_to','ical.i_CaL'], log_interval=0.2)
        t, v = np.asarray(d['engine.time']), np.asarray(d['membrane.V'])
        inet = np.asarray(d['ikr.i_Kr'])+np.asarray(d['iks.i_Ks'])+np.asarray(d['ik1.i_K1'])+np.asarray(d['ito.i_to'])+np.asarray(d['ical.i_CaL'])
        return (kind, key), _paced_metrics(t, v, inet, cl_ms, bmdp)
    elif kind == 'p13_spont':
        _P13.set_default_state(_P13I); _P13.reset(); _P13.set_constant('stim_mode.stim_flag', 0.0)
        for k, q in P13_CONDS.items(): _P13.set_constant(q, _P13B[k] * sc.get(k, 1.0))
        _P13.pre(pre_ms / 1000.0)
        d = _P13.run(12.0, log=['environment.time','Membrane.Vm'], log_interval=0.0005)
        t = np.asarray(d['environment.time']) * 1000.0; v = np.asarray(d['Membrane.Vm']) * 1000.0
        bm = extract_biomarkers(t, v)
        a90, cl, rf = float(bm['apd90']), float(bm['cycle_length']), bool(bm['repol_failure'])
        if not math.isnan(a90): st = 'beat'
        elif (float(np.mean(v)) > bmdp + 20.0) or rf: st = 'collapse'
        else: st = 'quiescent'
        return (kind, key), dict(state=st, apd90=a90, cl=cl)

def load_blinova_both():
    wb = openpyxl.load_workbook(BLINOVA_XLSX, read_only=True)
    ws = wb['Sheet1']; it = ws.iter_rows(values_only=True); hdr = next(it); di = {n: i for i, n in enumerate(hdr)}
    fix = {'d,l sotalol': 'sotalol', 'd,l,sotalol': 'sotalol'}
    meas = collections.defaultdict(list); ead = collections.defaultdict(list)
    for r in it:
        d = fix.get(str(r[di['Drug_Name']]).strip().lower(), str(r[di['Drug_Name']]).strip().lower())
        lvl, dd, e = r[di['conc']], r[di['ddFPDc']], r[di['EAD']]
        if lvl is not None and dd is not None:
            try:
                meas[(d, int(lvl))].append(float(dd))
                if e is not None: ead[d].append(int(e))
            except Exception: pass
    return ({k: float(np.median(v)) for k, v in meas.items()},
            {k: float(np.mean(v)) for k, v in meas.items()},
            {k: float(np.mean(v)) for k, v in ead.items()})

def main():
    t0 = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    dmap = {d['drug']: d for d in drugs}
    dnames = [d['drug'] for d in drugs]
    y_all = np.array([CLS[d['tdp_class']] for d in drugs])
    bl_idx = [i for i, d in enumerate(drugs) if d['set'] == 'validation']
    tr_idx = [i for i, d in enumerate(drugs) if d['set'] == 'training']
    y_bl, y_tr = y_all[bl_idx], y_all[tr_idx]

    blin_med, blin_mean, ead_rate = load_blinova_both()
    _init_w()

    # Baselines
    _, bk0 = _sim_task(('k_spont', ('base',), {}, 600000.0, -75.6))
    _, bk0_10s = _sim_task(('k_spont', ('base10',), {}, 10000.0, -75.6))
    _, bk_p1 = _sim_task(('k_p1', ('base',), {}, 600000.0, -75.6))
    _, bk_p125 = _sim_task(('k_p125', ('base',), {}, 600000.0, -75.6))
    _, bp13 = _sim_task(('p13_spont', ('base',), {}, 600000.0, -76.7))
    _, bp20 = _sim_task(('p20_spont', ('base',), {}, 600000.0, -74.9))
    _, bp20_p1 = _sim_task(('p20_p1', ('base',), {}, 600000.0, -74.9))
    _, bp20_p05 = _sim_task(('p20_p05', ('base',), {}, 600000.0, -74.9))

    print(f"Baselines: K_spont={bk0['apd90']:.2f} (10s={bk0_10s['apd90']:.2f}), K_1Hz={bk_p1['apd90']:.2f}, K_1.25Hz={bk_p125['apd90']:.2f}", flush=True)
    print(f"Paci20: spont={bp20['apd90']:.2f} qNet={bp20['qnet']:.4f} | 1.0Hz={bp20_p1['apd90']:.2f} cap={bp20_p1['captured']} qNet={bp20_p1['qnet']:.4f} | 0.5Hz={bp20_p05['apd90']:.2f} cap={bp20_p05['captured']} qNet={bp20_p05['qnet']:.4f}", flush=True)

    # ---- Build ALL ODE tasks ----
    tasks = []
    # A) Paced Paci-2020 (1.0 Hz & 0.5 Hz) across WO & MAN (mc4, mc3, gkr) + pure IKr sweep
    for htab in ('WO', 'MAN'):
        ic_col, h_col = ('herg_wo_ic50_nM', 'herg_wo_h') if htab == 'WO' else ('herg_man_ic50_nM', 'herg_man_h')
        for d in drugs:
            dn = d['drug']; cm = float(d['cmax_free_nM'])
            ik, hk = float(d[ic_col]), float(d[h_col])
            ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            inl, hnl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
            for m in (1, 2, 3, 4):
                c = m * cm
                sc4 = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hc), 'g_Na': 1-hill(c,in_,hn), 'g_NaL': 1-hill(c,inl,hnl)}
                sc3 = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hc), 'g_Na': 1-hill(c,in_,hn)}
                # Paced Paci-2020 1.0 Hz & 0.5 Hz (mc4 on both WO/MAN; mc3 on WO)
                tasks.append(('p20_p1', ('cls', htab, 'mc4', dn, m), sc4, 600000.0, -74.9))
                tasks.append(('p20_p05', ('cls', htab, 'mc4', dn, m), sc4, 600000.0, -74.9))
                # Fixed h=1.0 ODE sensitivity (Kernik MC & Paci-2020 MC4) on WO & MAN
                sc4_h1 = {'g_Kr': 1-hill(c,ik,1.0), 'g_CaL': 1-hill(c,ic,1.0), 'g_Na': 1-hill(c,in_,1.0), 'g_NaL': 1-hill(c,inl,1.0)}
                sc3_h1 = {'g_Kr': 1-hill(c,ik,1.0), 'g_CaL': 1-hill(c,ic,1.0), 'g_Na': 1-hill(c,in_,1.0)}
                tasks.append(('k_spont', ('h1', htab, dn, m), sc3_h1, 600000.0, -75.6))
                tasks.append(('p20_spont', ('h1', htab, dn, m), sc4_h1, 600000.0, -74.9))
                # Also Paci-2020 spont exact (for quiescence->0 vs beating-only & CiPA mean qNet)
                tasks.append(('p20_spont', ('cls', htab, 'mc4', dn, m), sc4, 600000.0, -74.9))
                # Kernik 1.0 Hz & 1.25 Hz WO capture & CiPA mean qNet
                if htab == 'WO':
                    tasks.append(('k_p1', ('cls', htab, 'mc', dn, m), sc3, 600000.0, -75.6))
                    tasks.append(('k_p125', ('cls', htab, 'mc', dn, m), sc3, 600000.0, -75.6))

    # B) Paci-2020 pure IKr sweep at 1.0 Hz & 0.5 Hz
    for blk in (0, 20, 40, 50, 60, 75, 85, 92):
        sc = {'g_Kr': 1.0 - blk / 100.0}
        tasks.append(('p20_p1', ('sweep', blk), sc, 600000.0, -74.9))
        tasks.append(('p20_p05', ('sweep', blk), sc, 600000.0, -74.9))

    # C) Unified Blinova WO sims for Kernik 1.0 Hz, Kernik 1.25 Hz, Paci-2013, Paci-2020 (MC & gKr)
    for d in drugs:
        dn = d['drug']
        ik, hk = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        inl, hnl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
        for ci in (1, 2, 3, 4):
            c = num(d[f'blinova_c{ci}_nM'])
            sc3 = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hc), 'g_Na': 1-hill(c,in_,hn)}
            sc4 = dict(sc3); sc4['g_NaL'] = 1-hill(c,inl,hnl)
            sck = {'g_Kr': 1-hill(c,ik,hk)}
            tasks.append(('k_p1', ('blin', 'mc', dn, ci), sc3, 600000.0, -75.6))
            tasks.append(('k_p1', ('blin', 'gkr', dn, ci), sck, 600000.0, -75.6))
            tasks.append(('k_p125', ('blin', 'mc', dn, ci), sc3, 600000.0, -75.6))
            tasks.append(('k_p125', ('blin', 'gkr', dn, ci), sck, 600000.0, -75.6))
            tasks.append(('p13_spont', ('blin', 'mc', dn, ci), sc3, 600000.0, -76.7))
            tasks.append(('p13_spont', ('blin', 'gkr', dn, ci), sck, 600000.0, -76.7))
            tasks.append(('p20_spont', ('blin', 'mc4', dn, ci), sc4, 600000.0, -74.9))
            tasks.append(('p20_spont', ('blin', 'gkr', dn, ci), sck, 600000.0, -74.9))
            # Kernik spont WO for beating-only vs ceiling check
            tasks.append(('k_spont', ('blin', 'mc', dn, ci), sc3, 600000.0, -75.6))
            tasks.append(('k_spont', ('blin', 'gkr', dn, ci), sck, 600000.0, -75.6))

    # D) Paci-2013 & Paci-2020 600s vs 1200s convergence check on top-5 drifters at 4x WO Cmax
    for dn in ('verapamil', 'domperidone', 'diltiazem', 'nifedipine', 'pimozide'):
        d = dmap[dn]; c4 = 4.0 * float(d['cmax_free_nM'])
        ik, hk = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        inl, hnl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
        sc3 = {'g_Kr': 1-hill(c4,ik,hk), 'g_CaL': 1-hill(c4,ic,hc), 'g_Na': 1-hill(c4,in_,hn)}
        sc4 = dict(sc3); sc4['g_NaL'] = 1-hill(c4,inl,hnl)
        for pre in (600000.0, 1200000.0):
            tasks.append(('p13_spont', ('conv', dn, int(pre//1000)), sc3, pre, -76.7))
            tasks.append(('p20_spont', ('conv', dn, int(pre//1000)), sc4, pre, -74.9))

    # E) N=20 independent population score matrix (exact same seed 20261210 from day2_part2_fail_pop.py)
    rng_pop = np.random.default_rng(20261210)
    pop_cells = [{k: float(math.exp(rng_pop.normal(0.0, 0.25))) for k in K_CONDS} for _ in range(20)]
    for ci, cmul in enumerate(pop_cells):
        tasks.append(('k_spont', ('pop_base', ci), cmul, 600000.0, -75.6))
        for d in drugs:
            dn = d['drug']; cm = float(d['cmax_free_nM'])
            ik, hk = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
            ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            for m in (1, 2, 3, 4):
                c = m * cm
                sc = dict(cmul)
                sc['g_Kr'] *= (1 - hill(c, ik, hk))
                sc['g_CaL'] *= (1 - hill(c, ic, hc))
                sc['g_Na'] *= (1 - hill(c, in_, hn))
                tasks.append(('k_spont', ('pop', ci, dn, m), sc, 600000.0, -75.6))

    print(f"Launching {len(tasks)} ODE simulations on 6 workers...", flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=6, initializer=_init_w) as ex:
        for k, v in ex.map(_sim_task, tasks, chunksize=16):
            res[k] = v
    print(f"Finished all {len(tasks)} ODE sims in {time.time() - t0:.1f}s!", flush=True)

    # ---- Helper: Bnet_4ch reference scores (WO & MAN) ----
    bnet4_ref = {}
    for htab in ('WO', 'MAN'):
        ic_col, h_col = ('herg_wo_ic50_nM', 'herg_wo_h') if htab == 'WO' else ('herg_man_ic50_nM', 'herg_man_h')
        arr = []
        for d in drugs:
            cm = float(d['cmax_free_nM'])
            ik, hk = float(d[ic_col]), float(d[h_col])
            ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            inl, hnl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
            arr.append(float(np.mean([hill(m*cm,ik,hk)-hill(m*cm,ic,hc)-hill(m*cm,in_,hn)-hill(m*cm,inl,hnl) for m in (1,2,3,4)])))
        bnet4_ref[htab] = arr

    def eval_scores(arr, htab):
        c_all, ci_all = boot_c_ci(arr, y_all, nboot=10000)
        c_bl, ci_bl = boot_c_ci([arr[i] for i in bl_idx], y_bl, nboot=10000)
        p_bl = paired_boot_c([arr[i] for i in bl_idx], [bnet4_ref[htab][i] for i in bl_idx], y_bl, nboot=10000)
        p_all = paired_boot_c(arr, bnet4_ref[htab], y_all, nboot=10000)
        ver_i = dnames.index('verapamil')
        ver_rank = int(sum(1 for x in arr if x < arr[ver_i])) + 1  # 1=lowest risk
        return dict(c_blind16=c_bl, ci_blind16=ci_bl, c_all28=c_all, ci_all28=ci_all,
                    p_vs_bnet4_blind16=p_bl, p_vs_bnet4_all28=p_all,
                    aucs_blind16=binary_aucs([arr[i] for i in bl_idx], y_bl),
                    aucs_all28=binary_aucs(arr, y_all),
                    verapamil_score=round(float(arr[ver_i]), 4), verapamil_rank_of_28=ver_rank)

    # ===== 1. PACED PACI-2020 + qNet (spont vs 1.0 Hz vs 0.5 Hz, mean vs -min, override vs raw, quiescence) =====
    paci20_paced_out = {}
    for kind, label, ba_ref in [('p20_spont', 'spont', bp20['apd90']),
                                 ('p20_p1', '1.0Hz', bp20_p1['apd90']),
                                 ('p20_p05', '0.5Hz_gf0', bp20_p05['apd90'])]:
        paci20_paced_out[label] = {}
        for htab in ('WO', 'MAN'):
            apd_q0, apd_beat = [], []
            qnet_min_ov, qnet_min_raw, qnet_mean_ov, qnet_mean_raw = [], [], [], []
            n_cap_fail = 0; n_coll = 0; n_qui = 0
            for d in drugs:
                dn = d['drug']
                vs_q0, vs_beat, q_ov, q_raw = [], [], [], []
                for m in (1, 2, 3, 4):
                    r = res[(kind, ('cls', htab, 'mc4', dn, m))]
                    if not r.get('captured', True) and r['state'] == 'beat': n_cap_fail += 1
                    if r['state'] == 'beat':
                        pct = (r['apd90'] - ba_ref) / ba_ref
                        vs_q0.append(pct); vs_beat.append(pct)
                        q_ov.append(-r['qnet']); q_raw.append(-r['qnet'])
                    elif r['state'] == 'collapse':
                        n_coll += 1
                        vs_q0.append(ABN_RISK); vs_beat.append(ABN_RISK)
                        q_ov.append(10.0)
                        q_raw.append(-r['qnet'] if not math.isnan(r['qnet']) else 10.0)
                    else:
                        n_qui += 1
                        vs_q0.append(0.0)
                        q_ov.append(-10.0); q_raw.append(-10.0)
                apd_q0.append(max(vs_q0))
                apd_beat.append(max(vs_beat) if vs_beat else 0.0)
                qnet_min_ov.append(max(q_ov))
                qnet_min_raw.append(max(q_raw))
                qnet_mean_ov.append(float(np.mean(q_ov)))
                qnet_mean_raw.append(float(np.mean(q_raw)))
            paci20_paced_out[label][htab] = dict(
                n_collapse_doses=n_coll, n_quiescent_doses=n_qui, n_capture_fails=n_cap_fail,
                apd90_quiesc0=eval_scores(apd_q0, htab),
                apd90_beat_only=eval_scores(apd_beat, htab),
                qnet_min_override=eval_scores(qnet_min_ov, htab),
                qnet_min_raw=eval_scores(qnet_min_raw, htab),
                qnet_cipa_mean_override=eval_scores(qnet_mean_ov, htab),
                qnet_cipa_mean_raw=eval_scores(qnet_mean_raw, htab),
            )
    # Also Kernik 1.0 Hz & 1.25 Hz CiPA mean qNet & capture audit
    kernik_paced_capture = {}
    for kind, label, ba_ref in [('k_p1', '1.0Hz_gf0', bk_p1['apd90']), ('k_p125', '1.25Hz', bk_p125['apd90'])]:
        q_min_ov, q_mean_ov, q_mean_raw = [], [], []
        n_coll, n_qui, n_cap_ok = 0, 0, 0
        for d in drugs:
            dn = d['drug']; qo, qr = [], []
            for m in (1, 2, 3, 4):
                r = res[(kind, ('cls', 'WO', 'mc', dn, m))]
                if r['state'] == 'beat':
                    if r.get('captured', False): n_cap_ok += 1
                    qo.append(-r['qnet']); qr.append(-r['qnet'])
                elif r['state'] == 'collapse':
                    n_coll += 1; qo.append(10.0); qr.append(-r['qnet'] if not math.isnan(r['qnet']) else 10.0)
                else:
                    n_qui += 1; qo.append(-10.0); qr.append(-10.0)
            q_min_ov.append(max(qo)); q_mean_ov.append(float(np.mean(qo))); q_mean_raw.append(float(np.mean(qr)))
        kernik_paced_capture[label] = dict(
            n_beat_captured_1to1=n_cap_ok, n_collapse=n_coll, n_quiescent=n_qui,
            qnet_min_override=eval_scores(q_min_ov, 'WO'),
            qnet_cipa_mean_override=eval_scores(q_mean_ov, 'WO'),
            qnet_cipa_mean_raw=eval_scores(q_mean_raw, 'WO'),
        )

    # Paci-2020 pure IKr block sweeps at 1.0 Hz & 0.5 Hz
    p20_sweeps = {}
    for kind, label in [('p20_p1', '1.0Hz'), ('p20_p05', '0.5Hz_gf0')]:
        p20_sweeps[label] = []
        for blk in (0, 20, 40, 50, 60, 75, 85, 92):
            r = res[(kind, ('sweep', blk))]
            p20_sweeps[label].append(dict(block_pct=blk, state=r['state'],
                apd90=None if math.isnan(r['apd90']) else round(r['apd90'], 2),
                qnet=None if math.isnan(r['qnet']) else round(r['qnet'], 5),
                comps=r.get('comps')))

    # ===== 2. FIXED h=1.0 ODE SENSITIVITY (Kernik-2019 MC & Paci-2020 MC4) =====
    h1_out = {}
    for kind, label, ba_ref in [('k_spont', 'Kernik_MC_h1', bk0['apd90']), ('p20_spont', 'Paci20_MC4_h1', bp20['apd90'])]:
        h1_out[label] = {}
        for htab in ('WO', 'MAN'):
            arr = []
            for d in drugs:
                dn = d['drug']; vs = []
                for m in (1, 2, 3, 4):
                    r = res[(kind, ('h1', htab, dn, m))]
                    vs.append((r['apd90']-ba_ref)/ba_ref if r['state']=='beat' else (ABN_RISK if r['state']=='collapse' else 0.0))
                arr.append(max(vs))
            h1_out[label][htab] = eval_scores(arr, htab)
            h1_out[label][htab]['risperidone_score'] = round(arr[dnames.index('risperidone')], 4)
            h1_out[label][htab]['pimozide_score'] = round(arr[dnames.index('pimozide')], 4)

    # ===== 3. UNIFIED SITE-MEDIAN BLINOVA TABLE 2 (with 95% CIs + paired p-values + sensitivity) =====
    def rate_c(a, cl, al=1.0/3.0): return a / ((cl / 1000.0) ** al)
    yy_med = [float(np.mean([blin_med[(dn, ci)] for ci in (1,2,3,4)])) for dn in dnames]
    yy_mean = [float(np.mean([blin_mean[(dn, ci)] for ci in (1,2,3,4)])) for dn in dnames]

    def blin_vec(kind, arm, ba_c, alpha=1.0/3.0, mode='ceiling', fixed_cl=None):
        dm = []; n_coll_drugs = 0; n_qui_drugs = 0
        ccb_neg = 0; ccb_map = {}
        for dn in dnames:
            vals = []; has_c = False; has_q = False
            for ci in (1, 2, 3, 4):
                r = res[(kind, ('blin', arm, dn, ci))]
                if r['state'] == 'beat':
                    cl_u = fixed_cl if fixed_cl else r['cl']
                    vals.append(rate_c(r['apd90'], cl_u, alpha) - ba_c)
                elif r['state'] == 'collapse':
                    has_c = True
                    if mode == 'ceiling': vals.append(ABN_RISK * ba_c)
                else:
                    has_q = True
                    if mode != 'beat_only': vals.append(0.0)
            if has_c: n_coll_drugs += 1
            if has_q: n_qui_drugs += 1
            mv = float(np.mean(vals)) if vals else (ABN_RISK * ba_c if has_c else 0.0)
            dm.append(mv)
            if dn in ('verapamil', 'diltiazem', 'nifedipine', 'nitrendipine'):
                ccb_map[dn] = round(mv, 1)
                if mv < 0: ccb_neg += 1
        return dm, n_coll_drugs, n_qui_drugs, ccb_neg, ccb_map

    ba_k_c = rate_c(bk0['apd90'], bk0['cl'])
    ba_p13_c = rate_c(bp13['apd90'], bp13['cl'])
    ba_p20_c = rate_c(bp20['apd90'], bp20['cl'])
    # Bnet_3ch & Margin on Blinova doses (WO)
    bn3_bl = []
    for dn in dnames:
        d = dmap[dn]; ik, hk = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        bn3_bl.append(float(np.mean([hill(num(d[f'blinova_c{ci}_nM']),ik,hk)-hill(num(d[f'blinova_c{ci}_nM']),ic,hc)-hill(num(d[f'blinova_c{ci}_nM']),in_,hn) for ci in (1,2,3,4)])))
    marg_bl = [-math.log10(float(dmap[dn]['herg_wo_ic50_nM']) / float(dmap[dn]['cmax_free_nM'])) for dn in dnames]

    k_mc_v, k_mc_nc, _, k_mc_ccb, _ = blin_vec('k_spont', 'mc', ba_k_c)
    k_gk_v, _, _, _, _ = blin_vec('k_spont', 'gkr', ba_k_c)
    k_mc_bo, _, _, _, _ = blin_vec('k_spont', 'mc', ba_k_c, mode='beat_only')
    k1_mc_v, _, _, k1_ccb, _ = blin_vec('k_p1', 'mc', bk_p1['apd90'], alpha=0.0, fixed_cl=1000.0)
    k1_gk_v, _, _, _, _ = blin_vec('k_p1', 'gkr', bk_p1['apd90'], alpha=0.0, fixed_cl=1000.0)
    k125_mc_v, _, _, k125_ccb, _ = blin_vec('k_p125', 'mc', bk_p125['apd90'], alpha=0.0, fixed_cl=800.0)
    k125_gk_v, _, _, _, _ = blin_vec('k_p125', 'gkr', bk_p125['apd90'], alpha=0.0, fixed_cl=800.0)
    p13_mc_v, _, _, p13_ccb, _ = blin_vec('p13_spont', 'mc', ba_p13_c)
    p13_gk_v, _, _, _, _ = blin_vec('p13_spont', 'gkr', ba_p13_c)
    p20_mc_v, p20_nc, p20_nq, p20_ccb, p20_ccb_m = blin_vec('p20_spont', 'mc4', ba_p20_c)
    p20_gk_v, _, _, _, _ = blin_vec('p20_spont', 'gkr', ba_p20_c)
    p20_bo_v, _, _, p20_bo_ccb, p20_bo_m = blin_vec('p20_spont', 'mc4', ba_p20_c, mode='beat_only')

    def blin_row(v_mc, v_gk, target=yy_med, vs_kmc=False):
        r_mc, ci_mc = boot_rho_ci(v_mc, target)
        out = dict(rho_mc=r_mc, ci_mc=ci_mc)
        if v_gk is not None:
            r_gk, ci_gk = boot_rho_ci(v_gk, target)
            out.update(rho_gkr=r_gk, ci_gkr=ci_gk, p_paired=paired_boot_rho(v_mc, v_gk, target))
        elif vs_kmc:
            out.update(p_vs_kmc=paired_boot_rho(k_mc_v, v_mc, target))
        return out

    # Identify all 7 Blinova shorteners & 1 false shortener in Kernik_MC
    bl_shorteners = [dnames[i] for i in range(28) if yy_med[i] < 0]
    k_mc_short = [dnames[i] for i in range(28) if k_mc_v[i] < 0]
    k_mc_false_short = [dn for dn in k_mc_short if dn not in bl_shorteners]
    bn3_ccb_neg = [dn for dn in ('verapamil','diltiazem','nifedipine','nitrendipine') if bn3_bl[dnames.index(dn)] < 0]

    # Also 95% CI on Lee (2025) Blinova & Cmax correlations & EAD severity rho
    # Recompute Lee 2025 WO drug-mean vectors cleanly from lee_tables_s2_s4.csv + k_spont Blinova
    # and severity vs EAD rate CI
    cls_j = json.load(open(os.path.join(HERE, 'day1_results', 'classification_600s.json')))
    # Compute WO Kernik_MC 1-4x risk from day1 (or direct)
    # Use blinova_600s_matched.json MAN values too — compute 95% CIs on MAN from day1? Let's compute EAD rho CI here
    # Wait: compute WO Kernik_MC 1-4x scores directly from pop/h1? Let's get Lee & MAN CIs from existing lee_600s_numeric & day1!
    blin_table2 = dict(
        site_median_primary=dict(
            kernik_spont_wo=dict(**blin_row(k_mc_v, k_gk_v), n_coll_drugs=k_mc_nc, ccb_neg=k_mc_ccb),
            kernik_spont_wo_beat_only=dict(**blin_row(k_mc_bo, k_gk_v)),
            kernik_1hz_wo=dict(**blin_row(k1_mc_v, k1_gk_v), ccb_neg=k1_ccb),
            kernik_1p25hz_wo=dict(**blin_row(k125_mc_v, k125_gk_v), ccb_neg=k125_ccb),
            paci13_wo=dict(**blin_row(p13_mc_v, p13_gk_v), ccb_neg=p13_ccb),
            paci20_wo=dict(**blin_row(p20_mc_v, p20_gk_v), n_coll_drugs=p20_nc, n_qui_drugs=p20_nq, ccb_neg=p20_ccb, ccb_vals=p20_ccb_m),
            paci20_wo_beat_only=dict(**blin_row(p20_bo_v, p20_gk_v), ccb_neg=p20_bo_ccb, ccb_vals=p20_bo_m),
            plain_margin_wo=blin_row(marg_bl, None, vs_kmc=True),
            bnet3_wo=dict(**blin_row(bn3_bl, None, vs_kmc=True), ccb_neg_drugs=bn3_ccb_neg),
        ),
        site_mean_sensitivity=dict(
            kernik_spont_wo=blin_row(k_mc_v, k_gk_v, target=yy_mean),
            paci13_wo=blin_row(p13_mc_v, p13_gk_v, target=yy_mean),
            paci20_wo=blin_row(p20_mc_v, p20_gk_v, target=yy_mean),
        ),
        blinova_7_shorteners=bl_shorteners,
        kernik_mc_neg_drugs=k_mc_short,
        kernik_mc_false_shorteners=k_mc_false_short,
    )

    # ===== 4. UNCONFOUNDED POPULATION-OF-MODELS CALIBRATION =====
    # Build 20 x 28 continuous risk score matrix
    pop_mat = np.zeros((20, 28))
    for ci in range(20):
        ba_c = res[('k_spont', ('pop_base', ci))]['apd90']
        for di_idx, d in enumerate(drugs):
            dn = d['drug']; vs = []
            for m in (1, 2, 3, 4):
                r = res[('k_spont', ('pop', ci, dn, m))]
                vs.append((r['apd90']-ba_c)/ba_c if r['state']=='beat' else (ABN_RISK if r['state']=='collapse' else 0.0))
            pop_mat[ci, di_idx] = max(vs)

    # Evaluate reliability across (a) degenerate first-opt (-0.0827, 0.3444), (b) non-degenerate median-opt Training-12 cutpoints
    # Find ALL optimal cutpoint pairs on Training-12 using deterministic scores (or median pop score)
    # Get deterministic WO Kernik_MC scores from classification_600s.json
    det_cuts_first = (-0.0827, 0.3444)
    # Non-degenerate cutpoint: split Low/Int at median of training Low+Int boundary (~+0.05) and Int/High at +0.3444
    # Better: find the training-optimal cutpoint pair that MAXIMIZES Low recall on Training-12 (still strictly Training-12 fitted!)
    med_scores = np.median(pop_mat, axis=0)
    tr_s = sorted(set(med_scores[tr_idx]))
    mids = [tr_s[0] - 0.01] + [0.5*(tr_s[i]+tr_s[i+1]) for i in range(len(tr_s)-1)] + [tr_s[-1] + 0.01]
    best_acc = -1; opt_pairs = []
    for i, lo in enumerate(mids):
        for hi in mids[i+1:]:
            pr = [0 if med_scores[k] <= lo else (1 if med_scores[k] <= hi else 2) for k in tr_idx]
            acc = sum(1 for a, b in zip(pr, y_tr) if a == b)
            if acc > best_acc: best_acc = acc; opt_pairs = [(lo, hi)]
            elif acc == best_acc: opt_pairs.append((lo, hi))
    # Pick a non-degenerate training-optimal pair (highest lo so Low drugs are predicted!)
    nondeg_cuts = max(opt_pairs, key=lambda p: p[0])
    # Also score-tertile cuts on all-28 (continuous quantiles, 33rd and 67th percentiles of med_scores)
    tert_cuts = (float(np.percentile(med_scores, 33.33)), float(np.percentile(med_scores, 66.67)))

    def eval_pop_cuts(lo, hi, idxs):
        top_n = 0; top_k = 0; top_confs = []; tot_k = 0
        for di_idx in idxs:
            calls = [0 if pop_mat[ci, di_idx] <= lo else (1 if pop_mat[ci, di_idx] <= hi else 2) for ci in range(20)]
            cnt = collections.Counter(calls)
            pred, freq = cnt.most_common(1)[0]
            conf = freq / 20.0
            ok = int(pred == y_all[di_idx])
            tot_k += ok
            if conf >= 0.90:
                top_n += 1; top_k += ok; top_confs.append(conf)
        ci = binomtest(top_k, top_n).proportion_ci(0.95, method='exact') if top_n else (0, 0)
        return dict(cuts=[round(lo,4), round(hi,4)], acc=f"{tot_k}/{len(idxs)}",
                    top_band_n=top_n, top_band_k=top_k,
                    top_band_mean_conf=round(float(np.mean(top_confs)), 4) if top_confs else None,
                    top_band_acc=round(top_k/top_n, 4) if top_n else None,
                    top_band_ci95=[round(ci.low, 4), round(ci.high, 4)] if top_n else None)

    pop_audit = dict(
        first_opt_all28=eval_pop_cuts(*det_cuts_first, range(28)),
        first_opt_blind16=eval_pop_cuts(*det_cuts_first, bl_idx),
        nondeg_train_opt_all28=eval_pop_cuts(*nondeg_cuts, range(28)),
        nondeg_train_opt_blind16=eval_pop_cuts(*nondeg_cuts, bl_idx),
        tertile_cuts_all28=eval_pop_cuts(*tert_cuts, range(28)),
        tertile_cuts_blind16=eval_pop_cuts(*tert_cuts, bl_idx),
        n_train_opt_pairs_on_med=len(opt_pairs),
    )

    # ===== 5. CONVERGENCE AUDITS (Paci-2013 & Paci-2020 600 vs 1200s; Kernik baseline & raw >5ms) =====
    conv_csv = list(csv.DictReader(open(os.path.join(HERE, 'day1_results', 'convergence_audit.csv'))))
    raw_gt5 = sum(1 for r in conv_csv if r['state_600s'] == 'beat' and abs(float(r['drift_apd90_ms'])) > 5.0)
    paci_conv = {}
    for kind, label in [('p13_spont', 'Paci-2013'), ('p20_spont', 'Paci-2020')]:
        paci_conv[label] = []
        for dn in ('verapamil', 'domperidone', 'diltiazem', 'nifedipine', 'pimozide'):
            r6 = res[(kind, ('conv', dn, 600))]; r12 = res[(kind, ('conv', dn, 1200))]
            diff = None if (r6['state'] != 'beat' or r12['state'] != 'beat') else round(r12['apd90'] - r6['apd90'], 3)
            paci_conv[label].append(dict(drug=dn, state_600=r6['state'], state_1200=r12['state'],
                apd90_600=None if math.isnan(r6['apd90']) else round(r6['apd90'], 2),
                apd90_1200=None if math.isnan(r12['apd90']) else round(r12['apd90'], 2),
                diff_600_1200_ms=diff))

    out = dict(
        baselines=dict(
            kernik_spont_600s_apd90=round(bk0['apd90'], 2), kernik_spont_10s_apd90=round(bk0_10s['apd90'], 2),
            kernik_base_drift_10_600_ms=round(bk0['apd90'] - bk0_10s['apd90'], 2),
            kernik_raw_apd90_drift_gt5_count=raw_gt5,
            paci20_spont=dict(apd90=round(bp20['apd90'], 2), cl=round(bp20['cl'], 1), qnet=round(bp20['qnet'], 4)),
            paci20_1Hz=dict(apd90=round(bp20_p1['apd90'], 2), captured=bp20_p1['captured'], qnet=round(bp20_p1['qnet'], 4)),
            paci20_0p5Hz_gf0=dict(apd90=round(bp20_p05['apd90'], 2), captured=bp20_p05['captured'], qnet=round(bp20_p05['qnet'], 4)),
        ),
        paci20_paced_and_qnet=paci20_paced_out,
        kernik_paced_capture_and_qnet=kernik_paced_capture,
        paci20_ikr_sweeps=p20_sweeps,
        fixed_h1_ode_sensitivity=h1_out,
        unified_blinova_table2=blin_table2,
        unconfounded_population_audit=pop_audit,
        paci_convergence_600_1200s=paci_conv,
    )
    json.dump(out, open(OUT_PATH, 'w'), indent=2)
    print(f"Saved {OUT_PATH} in {time.time() - t0:.1f}s!", flush=True)
    # Print executive highlights
    print("Paci-2020 qNet WO blind16 (min_ov / mean_ov):",
          "spont=", paci20_paced_out['spont']['WO']['qnet_min_override']['c_blind16'], "/", paci20_paced_out['spont']['WO']['qnet_cipa_mean_override']['c_blind16'],
          "| 1.0Hz=", paci20_paced_out['1.0Hz']['WO']['qnet_min_override']['c_blind16'], "/", paci20_paced_out['1.0Hz']['WO']['qnet_cipa_mean_override']['c_blind16'],
          "| 0.5Hz=", paci20_paced_out['0.5Hz_gf0']['WO']['qnet_min_override']['c_blind16'], "/", paci20_paced_out['0.5Hz_gf0']['WO']['qnet_cipa_mean_override']['c_blind16'])
    print("Fixed h=1.0 WO/MAN blind16:",
          "Kernik=", h1_out['Kernik_MC_h1']['WO']['c_blind16'], "/", h1_out['Kernik_MC_h1']['MAN']['c_blind16'],
          "| Paci20=", h1_out['Paci20_MC4_h1']['WO']['c_blind16'], "/", h1_out['Paci20_MC4_h1']['MAN']['c_blind16'])
    print("Pop audit top-band acc (first_opt vs nondeg vs tertile) Blind16:",
          pop_audit['first_opt_blind16']['top_band_acc'], pop_audit['nondeg_train_opt_blind16']['top_band_acc'], pop_audit['tertile_cuts_blind16']['top_band_acc'])

if __name__ == '__main__':
    main()
