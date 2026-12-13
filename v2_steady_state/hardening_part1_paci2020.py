#!/usr/bin/env python3
"""Hardening Pass Part 1 (600 s steady state, 4 workers):
  1. Paci-2020 (myokit/models commit e6d2105e87c5, native I_NaL & 6-current qNet):
     - 4-channel MC (I_Kr, I_CaL, I_Na, I_NaL), 3-channel MC, nested g_Kr-only
     - Native 6-current qNet (I_Kr + I_Ks + I_K1 + I_to + I_CaL + I_NaL)
     - Both WO and MAN hERG tables, 10k bootstrap CIs + paired p-values vs canonical mean Bnet_4ch
     - Concentration-matched Blinova (2018) true concentrations (WO) + 4 CCB curves
  2. Bnet formula sensitivity: mean vs max aggregation, fitted Hill h_i vs Mistry 2018 h=1
  3. Kernik-2019 1.0 Hz (CL=1000 ms, g_f=0) paced qNet + APD90 check (WO & MAN)
  4. Doss et al. (2012) physiological bounds audit on the N=20 independent & correlated populations
"""
import csv, json, math, os, sys, time, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
TA1 = os.path.join(CV, '..', 'ta1_causal_prototype')
sys.path.insert(0, TA1)

AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')
BLINOVA_XLSX = os.path.join(CV, 'source_data', 'Blinova_etal_2018_data.xlsx')
PACI20_MMT = os.path.join(HERE, 'paci_2020.mmt')
OUT_DIR = os.path.join(HERE, 'day2_results')
os.makedirs(OUT_DIR, exist_ok=True)

CLS = {'Low': 0, 'Intermediate': 1, 'High': 2}
P20_CONDS = {'g_Kr': 'ikr.g', 'g_CaL': 'ical.P_CaL', 'g_Na': 'ina.g', 'g_NaL': 'inal.g'}
P20_QNET_VARS = ['ikr.IKr', 'iks.IKs', 'ik1.IK1', 'ito.Ito', 'ical.ICaL', 'inal.INaL']
K_CONDS = {'g_Na':'ina.g_Na','g_CaL':'ical.p_CaL','g_Kr':'ikr.g_Kr','g_Ks':'iks.g_Ks','g_K1':'ik1.g_K1','g_to':'ito.g_to','g_f':'ifunny.g_f','g_CaT':'icat.g_CaT'}
K_QNET_VARS = ['ikr.i_Kr', 'iks.i_Ks', 'ik1.i_K1', 'ito.i_to', 'ical.i_CaL']

_P20 = _P20B = _P20I = None
_K1HZ = _K1HZB = _K1HZI = None

def _init_w():
    global _P20, _P20B, _P20I, _K1HZ, _K1HZB, _K1HZI
    import myokit
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import load_model
    m20, _, _ = myokit.load(PACI20_MMT)
    _P20B = {k: float(m20.get(q).eval()) for k, q in P20_CONDS.items()}
    _P20 = myokit.Simulation(m20)
    _P20I = list(_P20.default_state())

    mk = load_model()
    mk.get('engine.pace').set_binding('pace')
    mk.get('stimulus.amplitude').set_rhs(-5.0)
    _K1HZB = {k: float(mk.get(q).eval()) for k, q in K_CONDS.items()}
    proto = myokit.pacing.blocktrain(period=1000.0, duration=5.0, offset=50.0)
    _K1HZ = myokit.Simulation(mk, proto)
    _K1HZI = list(_K1HZ.default_state())

def _extract_p20(t, v):
    above = v > -30.0
    starts = np.where((~above[:-1]) & above[1:])[0]
    if len(starts) < 2:
        return dict(n_beats=len(starts), apd90=float('nan'), cl=float('nan'), mdp=float(v.min()), repol_failure=bool(np.mean(v > -20.0) > 0.5), starts=starts)
    peaks, apds, valid_starts = [], [], []
    for i in range(len(starts) - 1):
        i0, i1 = max(0, int(starts[i]) - 50), int(starts[i + 1])
        ts, vs = t[i0:i1], v[i0:i1]
        vmax, vmin = float(vs.max()), float(vs.min())
        if vmax - vmin < 40.0: continue
        ipk = int(np.argmax(vs))
        peaks.append(i0 + ipk)
        valid_starts.append(int(starts[i]))
        iup = int(np.argmax(np.gradient(vs[:max(2, ipk + 1)], ts[:max(2, ipk + 1)])))
        vthr = vmax - 0.90 * (vmax - vmin)
        irep = next((j for j in range(ipk, len(vs)) if vs[j] <= vthr), len(vs) - 1)
        apds.append(float(ts[irep] - ts[iup]))
    cls = np.diff(t[np.array(peaks)]) if len(peaks) >= 2 else np.array([])
    return dict(n_beats=len(apds), apd90=float(np.mean(apds)) if apds else float('nan'),
                cl=float(np.mean(cls)) if len(cls) else float('nan'), mdp=float(v.min()),
                repol_failure=False, starts=np.array(valid_starts))

def _sim_w(task):
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import extract_biomarkers
    kind, key, sc, bmdp = task
    if kind == 'p20':
        _P20.set_default_state(_P20I); _P20.reset()
        for k, q in P20_CONDS.items():
            _P20.set_constant(q, _P20B[k] * sc.get(k, 1.0))
        try:
            _P20.pre(600000.0)
            d = _P20.run(12000.0, log=['engine.time', 'membrane.V'] + P20_QNET_VARS, log_interval=0.2)
            t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
            bm = _extract_p20(t, v)
            a90, cl, mdp = float(bm['apd90']), float(bm['cycle_length'] if 'cycle_length' in bm else bm['cl']), float(bm['mdp'])
            qnet = float('nan')
            if not math.isnan(a90):
                st = 'beat'
                starts = bm['starts']
                if len(starts) >= 2:
                    i0, i1 = int(starts[0]), int(starts[1])
                    qnet = sum(float(np.trapezoid(np.asarray(d[c])[i0:i1], t[i0:i1]) / 1000.0) for c in P20_QNET_VARS)
            elif (float(np.mean(v)) > bmdp + 20.0) or bool(bm['repol_failure']):
                st = 'collapse'
            else:
                st = 'quiescent'
            return (kind, key), dict(state=st, apd90=a90, cl=cl, mdp=mdp, qnet=qnet)
        except Exception as e:
            return (kind, key), dict(state='error', apd90=float('nan'), cl=float('nan'), mdp=float('nan'), qnet=float('nan'), err=str(e))
    else:  # k1hz (g_f=0, P=1000 ms)
        _K1HZ.set_default_state(_K1HZI); _K1HZ.reset()
        for k, q in K_CONDS.items():
            mult = 0.0 if k == 'g_f' else sc.get(k, 1.0)
            _K1HZ.set_constant(q, _K1HZB[k] * mult)
        _K1HZ.pre(600000.0)
        d = _K1HZ.run(4000.0, log=['engine.time', 'membrane.V'] + K_QNET_VARS, log_interval=0.1)
        t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
        apds, qnets, mins = [], [], []
        for k in (1, 2):
            mk = (t >= 50.0 + k*1000.0) & (t < 50.0 + (k+1)*1000.0)
            ts, vs = t[mk], v[mk]; vmin, vmax = float(vs.min()), float(vs.max()); mins.append(vmin)
            qnets.append(sum(float(np.trapezoid(np.asarray(d[c])[mk], ts) / 1000.0) for c in K_QNET_VARS))
            if (vmax - vmin) >= 40.0 and vmin <= bmdp + 20.0:
                vthr = vmax - 0.90*(vmax - vmin); ipk = int(np.argmax(vs)); iup = int(np.argmax(np.gradient(vs[:200], ts[:200])))
                irep = next((j for j in range(ipk, len(vs)) if vs[j] <= vthr), None)
                if irep is not None: apds.append(float(ts[irep] - ts[iup]))
        if len(apds) == 2: st, a90 = 'beat', float(np.mean(apds))
        elif (float(np.mean(v)) > bmdp + 20.0) or (min(mins) > bmdp + 20.0): st, a90 = 'collapse', float('nan')
        else: st, a90 = 'quiescent', float('nan')
        return (kind, key), dict(state=st, apd90=a90, qnet=float(np.mean(qnets)))

def hill(c, ic, h): return 0.0 if (ic is None or ic <= 0 or c <= 0) else 1.0 / (1.0 + (ic / c) ** h)
def num(x):
    try: v = float(x); return v if v > 0 else None
    except: return None
def c_idx(s, y):
    pairs = [(i,j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    return float(np.mean([1.0 if s[i]>s[j] else (0.5 if s[i]==s[j] else 0.0) for i,j in pairs]))
def boot_ci(s, y, nb=10000, seed=42):
    rng = np.random.default_rng(seed); a = np.asarray(s, float); n = len(y); vals = []
    for _ in range(nb):
        idx = rng.integers(0, n, n); yi = y[idx]
        if len(set(yi)) < 2: continue
        vals.append(c_idx(a[idx], yi))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]
def pboot(s1, s2, y, nb=10000, seed=123):
    rng = np.random.default_rng(seed); a, b = np.asarray(s1, float), np.asarray(s2, float); n = len(y); diffs = []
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

def load_blinova_means():
    wb = openpyxl.load_workbook(BLINOVA_XLSX, read_only=True)
    ws = wb['Sheet1']; it = ws.iter_rows(values_only=True); hdr = next(it); di = {n: i for i, n in enumerate(hdr)}
    fix = {'d,l sotalol': 'sotalol', 'd,l,sotalol': 'sotalol'}
    by_dc = collections.defaultdict(list)
    for r in it:
        dn = fix.get(str(r[di['Drug_Name']]).strip().lower(), str(r[di['Drug_Name']]).strip().lower())
        c = r[di['conc']]; v = r[di['ddFPDc']]
        if c in (1,2,3,4) and v is not None:
            try:
                fv = float(v)
                if not math.isnan(fv): by_dc[(dn, int(c))].append(fv)
            except: pass
    return {k: float(np.mean(vs)) for k, vs in by_dc.items()}

def main():
    t0 = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    y_all = np.array([CLS[d['tdp_class']] for d in drugs])
    tr_idx = [i for i, d in enumerate(drugs) if d['set'] == 'training']
    bl_idx = [i for i, d in enumerate(drugs) if d['set'] == 'validation']
    y_bl = y_all[bl_idx]
    ver_idx = [i for i, d in enumerate(drugs) if d['drug'] == 'verapamil'][0]
    ran_idx = [i for i, d in enumerate(drugs) if d['drug'] == 'ranolazine'][0]
    bl_means = load_blinova_means()

    # ===== 1. Bnet formula sensitivity (mean vs max, fitted h_i vs Mistry h=1) =====
    bnet_sens = {}
    bnet4_canon = {}
    for htag, hc, hhc in [('WO', 'herg_wo_ic50_nM', 'herg_wo_h'), ('MAN', 'herg_man_ic50_nM', 'herg_man_h')]:
        bnet_sens[htag] = {}
        for variant, agg, use_h, use_nl in [
            ('Bnet_4ch_mean_Hill', 'mean', True, True),
            ('Bnet_4ch_max_Hill', 'max', True, True),
            ('Bnet_4ch_mean_h1_Mistry', 'mean', False, True),
            ('Bnet_4ch_max_h1_Mistry', 'max', False, True),
            ('Bnet_3ch_mean_Hill', 'mean', True, False),
            ('Bnet_3ch_max_Hill', 'max', True, False),
            ('Bnet_3ch_mean_h1_Mistry', 'mean', False, False),
            ('Bnet_3ch_max_h1_Mistry', 'max', False, False),
        ]:
            sc = []
            for d in drugs:
                cm = float(d['cmax_free_nM'])
                ik, hk = float(d[hc]), (float(d[hhc]) if use_h else 1.0)
                ic, hcc = num(d['ical_ic50_nM']), ((num(d['ical_h']) or 1.0) if use_h else 1.0)
                in_, hn = num(d['ina_ic50_nM']), ((num(d['ina_h']) or 1.0) if use_h else 1.0)
                inl, hnl = num(d['inal_ic50_nM']), ((num(d['inal_h']) or 1.0) if use_h else 1.0)
                vals = [hill(m*cm,ik,hk) - hill(m*cm,ic,hcc) - hill(m*cm,in_,hn) - (hill(m*cm,inl,hnl) if use_nl else 0.0) for m in (1,2,3,4)]
                sc.append(float(np.mean(vals)) if agg == 'mean' else float(np.max(vals)))
            if variant == 'Bnet_4ch_mean_Hill':
                bnet4_canon[htag] = sc
            a = np.asarray(sc)
            bnet_sens[htag][variant] = dict(
                c_blind16=round(c_idx(a[bl_idx], y_bl), 4), ci_blind16=boot_ci(a[bl_idx], y_bl),
                c_all28=round(c_idx(a, y_all), 4), ci_all28=boot_ci(a, y_all),
            )
    json.dump(bnet_sens, open(os.path.join(OUT_DIR, 'bnet_formula_sensitivity.json'), 'w'), indent=2)
    print('Wrote bnet_formula_sensitivity.json:', json.dumps({h: {k: (v['c_blind16'], v['c_all28']) for k, v in bnet_sens[h].items()} for h in bnet_sens}), flush=True)

    # ===== 2. Paci-2020 (4-ch, 3-ch, gKr, qNet, Blinova) + Kernik 1.0 Hz (g_f=0) =====
    _init_w()
    _, b_p20 = _sim_w(('p20', 'base', {}, -74.9))
    _, b_k1 = _sim_w(('k1hz', 'base', {}, -75.5))
    ba20, bcl20, bmdp20, bq20 = b_p20['apd90'], b_p20['cl'], b_p20['mdp'], b_p20['qnet']
    bapdc20 = ba20 / ((bcl20 / 1000.0) ** (1.0 / 3.0))
    print(f'Paci-2020 base: APD90={ba20:.2f} CL={bcl20:.2f} APD90c={bapdc20:.2f} MDP={bmdp20:.2f} qNet={bq20:.4f}', flush=True)
    print(f'Kernik 1Hz(gf=0) base: APD90={b_k1["apd90"]:.2f} qNet={b_k1["qnet"]:.4f}', flush=True)

    tasks = []
    for htag, hc, hhc in [('WO', 'herg_wo_ic50_nM', 'herg_wo_h'), ('MAN', 'herg_man_ic50_nM', 'herg_man_h')]:
        for d in drugs:
            dn = d['drug']; cm = float(d['cmax_free_nM'])
            ik, hk = float(d[hc]), float(d[hhc])
            ic, hcc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            inl, hnl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
            for m in (1, 2, 3, 4):
                c = m * cm
                sc4 = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hcc), 'g_Na': 1-hill(c,in_,hn), 'g_NaL': 1-hill(c,inl,hnl)}
                sc3 = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hcc), 'g_Na': 1-hill(c,in_,hn)}
                sck = {'g_Kr': 1-hill(c,ik,hk)}
                tasks.append(('p20', (htag, 'mc4', dn, m), sc4, bmdp20))
                tasks.append(('p20', (htag, 'mc3', dn, m), sc3, bmdp20))
                tasks.append(('p20', (htag, 'gkr', dn, m), sck, bmdp20))
                tasks.append(('k1hz', (htag, 'mc', dn, m), sc3, -75.5))
    # Paci-2020 Blinova true concentrations (WO: mc4 and gkr)
    for d in drugs:
        dn = d['drug']
        ik, hk = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic, hcc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        inl, hnl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
        for ci in (1, 2, 3, 4):
            c = num(d[f'blinova_c{ci}_nM'])
            sc4 = {'g_Kr': 1-hill(c,ik,hk), 'g_CaL': 1-hill(c,ic,hcc), 'g_Na': 1-hill(c,in_,hn), 'g_NaL': 1-hill(c,inl,hnl)}
            sck = {'g_Kr': 1-hill(c,ik,hk)}
            tasks.append(('p20', ('blinova', 'mc4', dn, ci), sc4, bmdp20))
            tasks.append(('p20', ('blinova', 'gkr', dn, ci), sck, bmdp20))

    print(f'Launching {len(tasks)} steady-state sims on 4 workers...', flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_w) as ex:
        for k, v in ex.map(_sim_w, tasks, chunksize=12):
            res[k] = v
    n_err = sum(1 for k, v in res.items() if k[0] == 'p20' and v['state'] == 'error')
    print(f'Finished {len(tasks)} sims ({n_err} Paci-2020 errors) in {time.time()-t0:.1f}s', flush=True)

    p20_out = {
        'model': 'Paci et al. 2020 hiPSC-CM (myokit/models commit e6d2105e87c5)',
        'baseline': dict(apd90_ms=round(ba20,2), cl_ms=round(bcl20,2), apd90c_ms=round(bapdc20,2), mdp_mV=round(bmdp20,2), qnet=round(bq20,5)),
        'n_solver_errors': n_err, 'tables': {},
    }
    k1_out = {'base_apd90_ms': round(b_k1['apd90'],2), 'base_qnet': round(b_k1['qnet'],5), 'tables': {}}

    def eval_scores(arr, htag, extra=None):
        a = np.asarray(arr, float)
        lo, hi = fit_first(a[tr_idx], y_all[tr_idx])
        pr = ['Low' if v<=lo else ('Intermediate' if v<=hi else 'High') for v in a]
        d = dict(
            c_blind16=round(c_idx(a[bl_idx], y_bl), 4), ci_blind16=boot_ci(a[bl_idx], y_bl),
            c_all28=round(c_idx(a, y_all), 4), ci_all28=boot_ci(a, y_all),
            p_vs_bnet4_blind16=pboot(a[bl_idx], [bnet4_canon[htag][i] for i in bl_idx], y_bl),
            p_vs_bnet4_all28=pboot(a, bnet4_canon[htag], y_all),
            acc_blind16=sum(1 for i in bl_idx if pr[i]==drugs[i]['tdp_class']),
            acc_all28=sum(1 for i in range(len(drugs)) if pr[i]==drugs[i]['tdp_class']),
            verapamil_pred=pr[ver_idx], verapamil_score=round(float(a[ver_idx]), 4),
            ranolazine_pred=pr[ran_idx], ranolazine_score=round(float(a[ran_idx]), 4),
        )
        if extra: d.update(extra)
        return d

    for htag in ('WO', 'MAN'):
        p20_out['tables'][htag] = {}
        for arm in ('mc4', 'mc3', 'gkr'):
            sc, colls = [], []
            for d in drugs:
                dn = d['drug']; vals = []; anyc = False
                for m in (1,2,3,4):
                    r = res[('p20', (htag, arm, dn, m))]
                    if r['state'] == 'beat': vals.append((r['apd90'] - ba20) / ba20)
                    elif r['state'] == 'collapse': vals.append(2.0); anyc = True
                    else: vals.append(0.0)
                sc.append(max(vals))
                if anyc: colls.append(dn)
            p20_out['tables'][htag][arm] = eval_scores(sc, htag, dict(n_collapse=len(colls), collapsed_drugs=sorted(colls)))
        # Paci-2020 native 6-current qNet (mc4)
        qsc = []
        for d in drugs:
            dn = d['drug']; qv = []
            for m in (1,2,3,4):
                r = res[('p20', (htag, 'mc4', dn, m))]
                if r['state'] == 'collapse': qv.append(1.0)
                elif r['state'] == 'beat' and not math.isnan(r['qnet']): qv.append(-r['qnet'])
                else: qv.append(-bq20)
            qsc.append(max(qv))
        p20_out['tables'][htag]['qnet_mc4'] = eval_scores(qsc, htag)

        # Kernik 1.0 Hz (g_f=0) APD90 and qNet
        k1a, k1q = [], []
        for d in drugs:
            dn = d['drug']; av, qv = [], []
            for m in (1,2,3,4):
                r = res[('k1hz', (htag, 'mc', dn, m))]
                if r['state'] == 'beat':
                    av.append((r['apd90'] - b_k1['apd90']) / b_k1['apd90'])
                    qv.append(-r['qnet'])
                elif r['state'] == 'collapse':
                    av.append(2.0); qv.append(1.0)
                else:
                    av.append(0.0); qv.append(-b_k1['qnet'])
            k1a.append(max(av)); k1q.append(max(qv))
        k1_out['tables'][htag] = dict(apd90=eval_scores(k1a, htag), qnet=eval_scores(k1q, htag))

    # Paci-2020 Blinova true concentrations + 4 CCBs
    bl20 = {}
    ccb20 = {}
    for arm in ('mc4', 'gkr'):
        dm_p, dm_o = [], []
        ccb_neg = []
        for d in drugs:
            dn = d['drug']; dp, do = [], []
            for ci in (1,2,3,4):
                r = res[('p20', ('blinova', arm, dn, ci))]
                if r['state'] == 'beat' and not math.isnan(r['cl']) and r['cl'] > 0:
                    apdc = r['apd90'] / ((r['cl'] / 1000.0) ** (1.0 / 3.0))
                    dp.append(apdc - bapdc20)
                elif r['state'] == 'collapse':
                    dp.append(2.0 * bapdc20)
                else:
                    dp.append(0.0)
                do.append(bl_means[(dn, ci)])
            mp, mo = float(np.mean(dp)), float(np.mean(do))
            dm_p.append(mp); dm_o.append(mo)
            if dn in ('verapamil', 'diltiazem', 'nifedipine', 'nitrendipine'):
                if mp < 0: ccb_neg.append(dn)
                if arm == 'mc4':
                    ccb20[dn] = dict(per_dose_ms=[round(x, 1) for x in dp], states=[res[('p20', ('blinova', arm, dn, ci))]['state'] for ci in (1,2,3,4)])
        rho = spearmanr(dm_p, dm_o)
        bl20[arm] = dict(drug_mean_rho=round(float(rho.correlation), 4), drug_mean_p=float(rho.pvalue), ccb_shortening=f'{len(ccb_neg)}/4', ccb_drugs=sorted(ccb_neg))
    p20_out['blinova_wo'] = bl20
    p20_out['blinova_ccb_mc4'] = ccb20

    json.dump(p20_out, open(os.path.join(OUT_DIR, 'paci2020_600s.json'), 'w'), indent=2)
    json.dump(k1_out, open(os.path.join(OUT_DIR, 'kernik_1hz_gf0_600s.json'), 'w'), indent=2)
    print('Wrote paci2020_600s.json:', json.dumps(p20_out, indent=2), flush=True)
    print('Wrote kernik_1hz_gf0_600s.json:', json.dumps(k1_out, indent=2), flush=True)

    # ===== 3. Doss et al. (2012) physiological bounds audit on the 20 baseline population cells =====
    from ipsc_cm_ap_model import IPSCModel, extract_biomarkers, EXPERIMENTAL_RANGES
    m0 = IPSCModel()
    CONDS = ['g_Kr', 'g_CaL', 'g_Na', 'g_Ks', 'g_K1', 'g_to', 'g_f', 'g_CaT']
    doss_out = {}
    for mode, seed in [('independent', 20261210), ('correlated', 20261211)]:
        rng = np.random.default_rng(seed)
        n_pass = 0; fails = []
        for idx in range(20):
            if mode == 'correlated':
                f = float(np.exp(rng.normal(0.0, 0.25))); ms = {c: f for c in CONDS}
            else:
                ms = {c: float(np.exp(rng.normal(0.0, 0.25))) for c in CONDS}
            m0.scale_conductances(ms)
            bm = extract_biomarkers(*m0.simulate(pre_ms=600000.0, run_ms=8000.0))
            ok = all(EXPERIMENTAL_RANGES[k][0] <= bm[k] <= EXPERIMENTAL_RANGES[k][1] for k in EXPERIMENTAL_RANGES)
            if ok: n_pass += 1
            else: fails.append((idx, {k: round(float(bm[k]), 1) for k in EXPERIMENTAL_RANGES}))
        doss_out[mode] = dict(n_pass_doss=f'{n_pass}/20', fails=fails)
    json.dump(doss_out, open(os.path.join(OUT_DIR, 'doss_population_audit.json'), 'w'), indent=2)
    print('Wrote doss_population_audit.json:', json.dumps(doss_out), flush=True)
    print(f'\nHardening Part 1 complete in {time.time()-t0:.1f}s!')

if __name__ == '__main__':
    main()
