#!/usr/bin/env python3
"""Enhancement Avenues 1-4 (600 s steady state):
  - Avenue 1: Kernik-2019 qNet (spontaneous + 1.25 Hz overdrive paced) on WO and MAN
  - Avenue 2: Independent second iPSC-CM model: Paci-2013 ventricular (Chaste CellML 8c9c042e33bb)
              on WO and MAN (classification + Blinova true concentrations + shortening)
  - Avenue 3: 1.25 Hz overdrive external pacing (P=800 ms, amp=-5 A/F, dur=5 ms) in Kernik-2019
              on WO and MAN (classification + Blinova true concentrations + shortening)
  - Avenue 4: Monte Carlo 5-fold inter-lab IC50 noise propagation (500 draws algebraic; 20 draws Kernik ODE)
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
PACI_CELLML = os.path.join(HERE, 'paci_2013_ventricular.cellml')
OUT_DIR = os.path.join(HERE, 'day2_results')
os.makedirs(OUT_DIR, exist_ok=True)

PRE_SS = 600000.0
RUN_MS = 8000.0
ABN_RISK = 2.0
CLS_IDX = {'Low': 0, 'Intermediate': 1, 'High': 2}
CLASSES = ['Low', 'Intermediate', 'High']
CUR_VARS = ['ikr.i_Kr', 'iks.i_Ks', 'ik1.i_K1', 'ito.i_to', 'ical.i_CaL']
KERNIK_CONDS = {
    'g_Na': 'ina.g_Na', 'g_CaL': 'ical.p_CaL', 'g_Kr': 'ikr.g_Kr',
    'g_Ks': 'iks.g_Ks', 'g_K1': 'ik1.g_K1', 'g_to': 'ito.g_to',
    'g_f': 'ifunny.g_f', 'g_CaT': 'icat.g_CaT',
}
PACI_CONDS = {'g_Kr': 'i_Kr.g_Kr', 'g_CaL': 'i_CaL.g_CaL', 'g_Na': 'i_Na.g_Na'}

# ---------- Worker globals ----------
_KM_SP = None; _KM_SP_BASE = None; _KM_SP_INIT = None
_KM_PC = None; _KM_PC_BASE = None; _KM_PC_INIT = None
_PM = None; _PM_BASE = None; _PM_INIT = None

def _init_kernik():
    global _KM_SP, _KM_SP_BASE, _KM_SP_INIT, _KM_PC, _KM_PC_BASE, _KM_PC_INIT
    import myokit
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import load_model
    m1 = load_model()
    _KM_SP_BASE = {k: float(m1.get(q).eval()) for k, q in KERNIK_CONDS.items()}
    _KM_SP = myokit.Simulation(m1)
    _KM_SP_INIT = list(_KM_SP.default_state())

    m2 = load_model()
    m2.get('engine.pace').set_binding('pace')
    m2.get('stimulus.amplitude').set_rhs(-5.0)
    _KM_PC_BASE = {k: float(m2.get(q).eval()) for k, q in KERNIK_CONDS.items()}
    proto = myokit.pacing.blocktrain(period=800.0, duration=5.0, offset=50.0)
    _KM_PC = myokit.Simulation(m2, proto)
    _KM_PC_INIT = list(_KM_PC.default_state())

def _init_paci():
    global _PM, _PM_BASE, _PM_INIT
    import myokit
    mp = myokit.formats.importer('cellml').model(PACI_CELLML)
    _PM_BASE = {k: float(mp.get(q).eval()) for k, q in PACI_CONDS.items()}
    _PM = myokit.Simulation(mp)
    _PM.set_constant('stim_mode.stim_flag', 0.0)
    _PM_INIT = list(_PM.default_state())

def _sim_kernik_sp_qnet(task):
    """Spontaneous Kernik-2019 600s returning APD90, CL, MDP, state, and beat qNet."""
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import extract_biomarkers
    key, scales, base_mdp = task
    _KM_SP.set_default_state(_KM_SP_INIT)
    _KM_SP.reset()
    for k, q in KERNIK_CONDS.items():
        _KM_SP.set_constant(q, _KM_SP_BASE[k] * scales.get(k, 1.0))
    _KM_SP.pre(PRE_SS)
    d = _KM_SP.run(RUN_MS, log=['engine.time', 'membrane.V'] + CUR_VARS, log_interval=0.1)
    t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
    bm = extract_biomarkers(t, v)
    a90 = float(bm['apd90']); cl = float(bm['cycle_length']); mdp = float(bm['mdp'])
    qnet = float('nan')
    if not math.isnan(a90):
        state = 'beat'
        dvdt = np.gradient(v, t)
        above = dvdt > 10.0
        starts = np.where((~above[:-1]) & (above[1:]))[0]
        if len(starts) >= 2:
            i0, i1 = int(starts[0]), int(starts[1])
            qnet = sum(float(np.trapezoid(np.asarray(d[c])[i0:i1], t[i0:i1]) / 1000.0) for c in CUR_VARS)
    elif base_mdp is not None and ((float(np.mean(v)) > base_mdp + 20.0) or bool(bm['repol_failure'])):
        state = 'collapse'
        # Also compute raw average 1s charge during collapse
        mk = (t >= t[0]) & (t <= t[0] + 1000.0)
        qnet = sum(float(np.trapezoid(np.asarray(d[c])[mk], t[mk]) / 1000.0) for c in CUR_VARS)
    else:
        state = 'quiescent'
    return key, dict(state=state, apd90=a90, cl=cl, mdp=mdp, qnet=qnet)

def _sim_kernik_paced(task):
    """1.25 Hz overdrive paced Kernik-2019 (P=800 ms, amp=-5 A/F, dur=5 ms) at 600s."""
    key, scales, base_mdp = task
    _KM_PC.set_default_state(_KM_PC_INIT)
    _KM_PC.reset()
    for k, q in KERNIK_CONDS.items():
        _KM_PC.set_constant(q, _KM_PC_BASE[k] * scales.get(k, 1.0))
    _KM_PC.pre(PRE_SS)
    d = _KM_PC.run(3200.0, log=['engine.time', 'membrane.V'] + CUR_VARS, log_interval=0.1)
    t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
    # Analyze cycles 1 and 2: [850, 1650) and [1650, 2450)
    apds, qnets, mins, maxs = [], [], [], []
    for k in (1, 2):
        t0, t1 = 50.0 + k * 800.0, 50.0 + (k + 1) * 800.0
        mk = (t >= t0) & (t < t1)
        ts, vs = t[mk], v[mk]
        vmin, vmax = float(vs.min()), float(vs.max())
        mins.append(vmin); maxs.append(vmax)
        qnets.append(sum(float(np.trapezoid(np.asarray(d[c])[mk], ts) / 1000.0) for c in CUR_VARS))
        amp = vmax - vmin
        if amp >= 40.0 and vmin <= base_mdp + 20.0:
            vthr = vmax - 0.90 * amp
            ipk = int(np.argmax(vs))
            iup = int(np.argmax(np.gradient(vs[:200], ts[:200])))
            irep = None
            for j in range(ipk, len(vs)):
                if vs[j] <= vthr:
                    irep = j; break
            if irep is not None:
                apds.append(float(ts[irep] - ts[iup]))
    vmin_all = float(min(mins)); vmax_all = float(max(maxs))
    qnet = float(np.mean(qnets))
    if len(apds) == 2:
        state = 'beat'
        a90 = float(np.mean(apds))
    elif (float(np.mean(v)) > base_mdp + 20.0) or (vmin_all > base_mdp + 20.0):
        state = 'collapse'
        a90 = float('nan')
    else:
        state = 'quiescent'
        a90 = float('nan')
    return key, dict(state=state, apd90=a90, cl=800.0, mdp=vmin_all, peak=vmax_all, qnet=qnet)

def _sim_paci(task):
    """Spontaneous Paci-2013 ventricular-like hiPSC-CM at 600 s steady state."""
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import extract_biomarkers
    key, scales, base_mdp = task
    _PM.set_default_state(_PM_INIT)
    _PM.reset()
    _PM.set_constant('stim_mode.stim_flag', 0.0)
    for k, q in PACI_CONDS.items():
        _PM.set_constant(q, _PM_BASE[k] * scales.get(k, 1.0))
    try:
        _PM.pre(600.0)
        d = _PM.run(12.0, log=['environment.time', 'Membrane.Vm'], log_interval=0.0005)
        t = np.asarray(d['environment.time']) * 1000.0
        v = np.asarray(d['Membrane.Vm']) * 1000.0
        bm = extract_biomarkers(t, v)
        a90 = float(bm['apd90']); cl = float(bm['cycle_length']); mdp = float(bm['mdp'])
        if not math.isnan(a90):
            state = 'beat'
        elif base_mdp is not None and ((float(np.mean(v)) > base_mdp + 20.0) or bool(bm['repol_failure'])):
            state = 'collapse'
        else:
            state = 'quiescent'
        return key, dict(state=state, apd90=a90, cl=cl, mdp=mdp)
    except Exception as e:
        return key, dict(state='error', apd90=float('nan'), cl=float('nan'), mdp=float('nan'), err=str(e))

def _sim_kernik_fast(task):
    """Spontaneous Kernik-2019 600s APD90 only (for Monte Carlo noise propagation)."""
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import extract_biomarkers
    key, scales, base_mdp = task
    _KM_SP.set_default_state(_KM_SP_INIT)
    _KM_SP.reset()
    for k, q in KERNIK_CONDS.items():
        _KM_SP.set_constant(q, _KM_SP_BASE[k] * scales.get(k, 1.0))
    _KM_SP.pre(PRE_SS)
    d = _KM_SP.run(RUN_MS, log=['engine.time', 'membrane.V'], log_interval=0.1)
    t = np.asarray(d['engine.time']); v = np.asarray(d['membrane.V'])
    bm = extract_biomarkers(t, v)
    a90 = float(bm['apd90']); mdp = float(bm['mdp'])
    if not math.isnan(a90):
        state = 'beat'
    elif base_mdp is not None and ((float(np.mean(v)) > base_mdp + 20.0) or bool(bm['repol_failure'])):
        state = 'collapse'
    else:
        state = 'quiescent'
    return key, dict(state=state, apd90=a90, mdp=mdp)

# ---------- Helpers ----------
def hill(c, ic50, h):
    if ic50 is None or ic50 <= 0 or c <= 0: return 0.0
    return 1.0 / (1.0 + (ic50 / c) ** h)

def num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None

def c_index(scores, labels):
    s = np.asarray(scores, float); y = np.asarray([CLS_IDX[c] for c in labels])
    pairs = [(i, j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    return float(np.mean([1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0) for i, j in pairs]))

def boot_c_ci(scores, labels, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    s = np.asarray(scores, float); y = np.asarray([CLS_IDX[c] for c in labels])
    n = len(y); vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yi = y[idx]; si = s[idx]
        if len(set(yi)) < 2: continue
        pairs = [(i, j) for i in range(n) for j in range(n) if yi[i] > yi[j]]
        vals.append(float(np.mean([1.0 if si[i] > si[j] else (0.5 if si[i] == si[j] else 0.0) for i, j in pairs])))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

def paired_boot_p(s1, s2, labels, n_boot=5000, seed=123):
    rng = np.random.default_rng(seed)
    a = np.asarray(s1, float); b = np.asarray(s2, float); y = np.asarray([CLS_IDX[c] for c in labels])
    n = len(y); diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yi = y[idx]
        if len(set(yi)) < 2: continue
        ai, bi = a[idx], b[idx]
        pairs = [(i, j) for i in range(n) for j in range(n) if yi[i] > yi[j]]
        c1 = float(np.mean([1.0 if ai[i] > ai[j] else (0.5 if ai[i] == ai[j] else 0.0) for i, j in pairs]))
        c2 = float(np.mean([1.0 if bi[i] > bi[j] else (0.5 if bi[i] == bi[j] else 0.0) for i, j in pairs]))
        diffs.append(c1 - c2)
    diffs = np.asarray(diffs)
    p = float(2.0 * min(np.mean(diffs >= 0), np.mean(diffs <= 0)))
    return round(min(1.0, p), 4), [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)]

def fit_first_cuts(scores, labels):
    s = np.asarray(scores, float); y = np.asarray([CLS_IDX[c] for c in labels])
    cand = np.unique(s)
    mids = [-np.inf] + [float((cand[i] + cand[i + 1]) / 2.0) for i in range(len(cand) - 1)]
    cuts = sorted(set(mids + [float(c) for c in cand]))
    best_acc, best = -1.0, (0.0, 0.0)
    for i in range(len(cuts)):
        for j in range(i, len(cuts)):
            lo, hi = cuts[i], cuts[j]
            pred = np.where(s <= lo, 0, np.where(s <= hi, 1, 2))
            acc = float(np.mean(pred == y))
            if acc > best_acc:
                best_acc, best = acc, (lo, hi)
    return best

def bnet_score(d, herg_col, h_col, include_inal=True):
    cmax = float(d['cmax_free_nM'])
    ic_k, h_k = float(d[herg_col]), float(d[h_col])
    ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
    ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
    ic_nl, h_nl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
    vals = []
    for m in (1, 2, 3, 4):
        c = m * cmax
        bk = hill(c, ic_k, h_k)
        bc = hill(c, ic_c, h_c)
        bn = hill(c, ic_n, h_n)
        bnl = hill(c, ic_nl, h_nl) if include_inal else 0.0
        vals.append(bk - bc - bn - bnl)
    return float(np.mean(vals))

def load_blinova_means():
    wb = openpyxl.load_workbook(BLINOVA_XLSX, read_only=True)
    ws = wb['Sheet1']; it = ws.iter_rows(values_only=True); hdr = next(it); di = {n: i for i, n in enumerate(hdr)}
    fix = {'d,l sotalol': 'sotalol', 'd,l,sotalol': 'sotalol'}
    by_dc = collections.defaultdict(list)
    for r in it:
        dn = fix.get(str(r[di['Drug_Name']]).strip().lower(), str(r[di['Drug_Name']]).strip().lower())
        conc = r[di['conc']]
        v = r[di['ddFPDc']]
        if conc in (1, 2, 3, 4) and v is not None:
            try:
                fv = float(v)
                if not math.isnan(fv):
                    by_dc[(dn, int(conc))].append(fv)
            except (TypeError, ValueError):
                pass
    return {k: float(np.mean(vs)) for k, vs in by_dc.items()}

def main():
    t0 = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    train = [d for d in drugs if d['set'] == 'training']
    valid = [d for d in drugs if d['set'] == 'validation']
    bl_means = load_blinova_means()
    # Identify the 7 Blinova shorteners (drug-mean ddFPDc < -10 ms across concentrations)
    bl_drug_mean = {d['drug']: float(np.mean([bl_means[(d['drug'], c)] for c in (1,2,3,4) if (d['drug'], c) in bl_means])) for d in drugs}
    shorteners = sorted(dn for dn, v in bl_drug_mean.items() if v < -10.0)
    print(f'Blinova shorteners ({len(shorteners)}): {shorteners}', flush=True)

    # Precompute Bnet benchmarks for paired comparisons
    bnet4 = {h: {d['drug']: bnet_score(d, f'herg_{h}_ic50_nM', f'herg_{h}_h', True) for d in drugs} for h in ('wo', 'man')}
    bnet3 = {h: {d['drug']: bnet_score(d, f'herg_{h}_ic50_nM', f'herg_{h}_h', False) for d in drugs} for h in ('wo', 'man')}

    # ================================================================
    # AVENUES 1 & 3: Kernik spontaneous qNet + 1.25 Hz overdrive paced
    # ================================================================
    print('\n=== Running Avenues 1 & 3 (Kernik qNet + 1.25 Hz overdrive paced) ===', flush=True)
    # Baselines first
    _init_kernik()
    _, base_sp = _sim_kernik_sp_qnet(('base', {}, -75.6))
    _, base_pc = _sim_kernik_paced(('base', {}, -74.8))
    print(f'Kernik spont base: APD90={base_sp["apd90"]:.2f}, CL={base_sp["cl"]:.2f}, qNet={base_sp["qnet"]:.4f}', flush=True)
    print(f'Kernik paced base: APD90={base_pc["apd90"]:.2f}, CL={base_pc["cl"]:.2f}, qNet={base_pc["qnet"]:.4f}', flush=True)

    sp_tasks, pc_tasks = [], []
    for htag in ('wo', 'man'):
        for d in drugs:
            dn = d['drug']; cmax = float(d['cmax_free_nM'])
            ic_k, h_k = float(d[f'herg_{htag}_ic50_nM']), float(d[f'herg_{htag}_h'])
            ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            for mult in (1, 2, 3, 4):
                c = mult * cmax
                sc_mc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
                sc_kr = {'g_Kr': 1 - hill(c, ic_k, h_k)}
                sp_tasks.append(((htag, 'mc', dn, mult), sc_mc, base_sp['mdp']))
                pc_tasks.append(((htag, 'mc', dn, mult), sc_mc, base_pc['mdp']))
                pc_tasks.append(((htag, 'gkr', dn, mult), sc_kr, base_pc['mdp']))
    # Blinova true concentrations for paced (WO only, mc & gkr)
    for d in drugs:
        dn = d['drug']
        ic_k, h_k = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for ci in (1, 2, 3, 4):
            c = num(d[f'blinova_c{ci}_nM'])
            if c is None: continue
            sc_mc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
            sc_kr = {'g_Kr': 1 - hill(c, ic_k, h_k)}
            pc_tasks.append((('blinova', 'mc', dn, ci), sc_mc, base_pc['mdp']))
            pc_tasks.append((('blinova', 'gkr', dn, ci), sc_kr, base_pc['mdp']))

    sp_res, pc_res = {}, {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_kernik) as ex:
        for k, v in ex.map(_sim_kernik_sp_qnet, sp_tasks, chunksize=8):
            sp_res[k] = v
        for k, v in ex.map(_sim_kernik_paced, pc_tasks, chunksize=8):
            pc_res[k] = v
    print(f'Finished Kernik qNet ({len(sp_tasks)}) + Paced ({len(pc_tasks)}) in {time.time()-t0:.1f}s', flush=True)

    # Evaluate Avenue 1 (qNet: spontaneous and 1.25 Hz paced; both with collapse=worst and raw)
    av1 = {'base_spont_qnet': round(base_sp['qnet'], 5), 'base_paced_qnet': round(base_pc['qnet'], 5), 'tables': {}}
    for htag in ('wo', 'man'):
        tab = {}
        for mode, res_d, b_a90 in [('spont', sp_res, base_sp['apd90']), ('paced', pc_res, base_pc['apd90'])]:
            sc_qnet_ov, sc_qnet_raw, sc_apd = {}, {}, {}
            for d in drugs:
                dn = d['drug']
                q_ov, q_raw, a_vals = [], [], []
                for m in (1, 2, 3, 4):
                    r = res_d[(htag, 'mc', dn, m)]
                    # lower qNet = higher risk -> negate qNet
                    if r['state'] == 'collapse':
                        q_ov.append(1.0) # strictly above any beating -qNet (since beating -qNet ~ -0.15 to +0.05)
                        q_raw.append(-r['qnet'] if not math.isnan(r['qnet']) else 1.0)
                        a_vals.append(ABN_RISK)
                    elif r['state'] == 'beat':
                        q_ov.append(-r['qnet'])
                        q_raw.append(-r['qnet'])
                        a_vals.append((r['apd90'] - b_a90) / b_a90)
                    else:
                        q_ov.append(-base_sp['qnet'] if mode=='spont' else -base_pc['qnet'])
                        q_raw.append(-base_sp['qnet'] if mode=='spont' else -base_pc['qnet'])
                        a_vals.append(0.0)
                sc_qnet_ov[dn] = max(q_ov)
                sc_qnet_raw[dn] = max(q_raw)
                sc_apd[dn] = max(a_vals)
            for qname, qsc in [(f'{mode}_qnet_coll_override', sc_qnet_ov), (f'{mode}_qnet_raw', sc_qnet_raw)]:
                s_all = [qsc[d['drug']] for d in drugs]; y_all = [d['tdp_class'] for d in drugs]
                s_bl = [qsc[d['drug']] for d in valid]; y_bl = [d['tdp_class'] for d in valid]
                p_vs_b4, d_b4 = paired_boot_p(s_all, [bnet4[htag][d['drug']] for d in drugs], y_all)
                p_vs_apd, d_apd = paired_boot_p(s_all, [sc_apd[d['drug']] for d in drugs], y_all)
                tab[qname] = dict(
                    c_all28=round(c_index(s_all, y_all), 4), ci_all28=boot_c_ci(s_all, y_all),
                    c_blind16=round(c_index(s_bl, y_bl), 4), ci_blind16=boot_c_ci(s_bl, y_bl),
                    p_vs_bnet4_all28=p_vs_b4, diff_vs_bnet4_ci=d_b4,
                    p_vs_apd_all28=p_vs_apd, diff_vs_apd_ci=d_apd,
                    verapamil_score=round(qsc['verapamil'], 5),
                )
        av1['tables'][htag] = tab
    json.dump(av1, open(os.path.join(OUT_DIR, 'avenue1_qnet_600s.json'), 'w'), indent=2)
    print('Wrote avenue1_qnet_600s.json:', json.dumps(av1, indent=2), flush=True)

    # Evaluate Avenue 3 (1.25 Hz overdrive paced APD90 vs spontaneous)
    av3 = {'base_apd90_ms': round(base_pc['apd90'], 2), 'cl_ms': 800.0, 'amp_AF': -5.0, 'dur_ms': 5.0, 'tables': {}}
    for htag in ('wo', 'man'):
        tab = {}
        for arm in ('mc', 'gkr'):
            sc = {}
            coll_drugs = []
            for d in drugs:
                dn = d['drug']
                vals = []
                any_c = False
                for m in (1, 2, 3, 4):
                    r = pc_res[(htag, arm, dn, m)]
                    if r['state'] == 'beat': vals.append((r['apd90'] - base_pc['apd90']) / base_pc['apd90'])
                    elif r['state'] == 'collapse': vals.append(ABN_RISK); any_c = True
                    else: vals.append(0.0)
                sc[dn] = max(vals)
                if any_c: coll_drugs.append(dn)
            lo, hi = fit_first_cuts([sc[d['drug']] for d in train], [d['tdp_class'] for d in train])
            pred = {dn: ('Low' if v <= lo else ('Intermediate' if v <= hi else 'High')) for dn, v in sc.items()}
            s_all = [sc[d['drug']] for d in drugs]; y_all = [d['tdp_class'] for d in drugs]
            s_bl = [sc[d['drug']] for d in valid]; y_bl = [d['tdp_class'] for d in valid]
            p_b4, _ = paired_boot_p(s_all, [bnet4[htag][d['drug']] for d in drugs], y_all)
            tab[arm] = dict(
                c_all28=round(c_index(s_all, y_all), 4), ci_all28=boot_c_ci(s_all, y_all),
                c_blind16=round(c_index(s_bl, y_bl), 4), ci_blind16=boot_c_ci(s_bl, y_bl),
                p_vs_bnet4_all28=p_b4,
                acc_all28=sum(1 for d in drugs if pred[d['drug']]==d['tdp_class']),
                acc_blind16=sum(1 for d in valid if pred[d['drug']]==d['tdp_class']),
                verapamil_pred=pred['verapamil'], verapamil_score=round(sc['verapamil'], 4),
                n_collapse=len(coll_drugs), collapsed_drugs=sorted(coll_drugs),
            )
        av3['tables'][htag] = tab

    # Paced Blinova correlation + shortening (WO)
    bl_pc = {}
    for arm in ('mc', 'gkr'):
        dm_pred, dm_obs = [], []
        short_rec = []
        for d in drugs:
            dn = d['drug']
            dp_vals, do_vals = [], []
            for ci in (1, 2, 3, 4):
                if ('blinova', arm, dn, ci) not in pc_res or (dn, ci) not in bl_means: continue
                r = pc_res[('blinova', arm, dn, ci)]
                if r['state'] == 'beat':
                    # Paced at fixed 800 ms -> dAPD90 = dAPD90c directly!
                    dp_vals.append(r['apd90'] - base_pc['apd90'])
                elif r['state'] == 'collapse':
                    dp_vals.append(2.0 * base_pc['apd90'])
                else:
                    dp_vals.append(0.0)
                do_vals.append(bl_means[(dn, ci)])
            if dp_vals:
                mp_v, mo_v = float(np.mean(dp_vals)), float(np.mean(do_vals))
                dm_pred.append(mp_v); dm_obs.append(mo_v)
                if dn in shorteners and mp_v < -5.0:
                    short_rec.append(dn)
        rho = spearmanr(dm_pred, dm_obs)
        bl_pc[arm] = dict(
            drug_mean_rho=round(float(rho.correlation), 4), drug_mean_p=float(rho.pvalue),
            shortening_recovered=f'{len(short_rec)}/{len(shorteners)}', short_drugs=sorted(short_rec),
            verapamil_top_state=pc_res[('blinova', arm, 'verapamil', 4)]['state'],
        )
    av3['blinova_wo'] = bl_pc
    json.dump(av3, open(os.path.join(OUT_DIR, 'avenue3_paced_600s.json'), 'w'), indent=2)
    print('Wrote avenue3_paced_600s.json:', json.dumps(av3, indent=2), flush=True)

    # ================================================================
    # AVENUE 2: Paci-2013 Ventricular hiPSC-CM (600 s steady state)
    # ================================================================
    print('\n=== Running Avenue 2 (Paci-2013 ventricular, 600 s steady state) ===', flush=True)
    t_p0 = time.time()
    _init_paci()
    _, base_paci = _sim_paci(('base', {}, -76.7))
    ba_p, bcl_p, bmdp_p = base_paci['apd90'], base_paci['cl'], base_paci['mdp']
    bapdc_p = ba_p / ((bcl_p / 1000.0) ** (1.0 / 3.0))
    print(f'Paci-2013 base: APD90={ba_p:.2f} ms, CL={bcl_p:.2f} ms, APD90c={bapdc_p:.2f} ms, MDP={bmdp_p:.2f} mV', flush=True)

    paci_tasks = []
    for htag in ('wo', 'man'):
        for d in drugs:
            dn = d['drug']; cmax = float(d['cmax_free_nM'])
            ic_k, h_k = float(d[f'herg_{htag}_ic50_nM']), float(d[f'herg_{htag}_h'])
            ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            for mult in (1, 2, 3, 4):
                c = mult * cmax
                sc_mc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
                sc_kr = {'g_Kr': 1 - hill(c, ic_k, h_k)}
                paci_tasks.append(((htag, 'mc', dn, mult), sc_mc, bmdp_p))
                paci_tasks.append(((htag, 'gkr', dn, mult), sc_kr, bmdp_p))
    for d in drugs:
        dn = d['drug']
        ic_k, h_k = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for ci in (1, 2, 3, 4):
            c = num(d[f'blinova_c{ci}_nM'])
            if c is None: continue
            sc_mc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
            sc_kr = {'g_Kr': 1 - hill(c, ic_k, h_k)}
            paci_tasks.append((('blinova', 'mc', dn, ci), sc_mc, bmdp_p))
            paci_tasks.append((('blinova', 'gkr', dn, ci), sc_kr, bmdp_p))

    paci_res = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_paci) as ex:
        for k, v in ex.map(_sim_paci, paci_tasks, chunksize=8):
            paci_res[k] = v
    n_err = sum(1 for v in paci_res.values() if v['state'] == 'error')
    print(f'Finished Paci-2013 ({len(paci_tasks)} sims, {n_err} errors) in {time.time()-t_p0:.1f}s', flush=True)

    av2 = {
        'model': 'Paci et al. 2013 ventricular hiPSC-CM (Chaste CellML 8c9c042e33bb)',
        'baseline': dict(apd90_ms=round(ba_p, 2), cl_ms=round(bcl_p, 2), apd90c_ms=round(bapdc_p, 2), mdp_mV=round(bmdp_p, 2)),
        'n_solver_errors': n_err, 'tables': {},
    }
    for htag in ('wo', 'man'):
        tab = {}
        for arm in ('mc', 'gkr'):
            sc = {}
            coll_d = []
            for d in drugs:
                dn = d['drug']; vals = []; any_c = False
                for m in (1, 2, 3, 4):
                    r = paci_res[(htag, arm, dn, m)]
                    if r['state'] == 'beat': vals.append((r['apd90'] - ba_p) / ba_p)
                    elif r['state'] == 'collapse': vals.append(ABN_RISK); any_c = True
                    else: vals.append(0.0)
                sc[dn] = max(vals)
                if any_c: coll_d.append(dn)
            lo, hi = fit_first_cuts([sc[d['drug']] for d in train], [d['tdp_class'] for d in train])
            pred = {dn: ('Low' if v <= lo else ('Intermediate' if v <= hi else 'High')) for dn, v in sc.items()}
            s_all = [sc[d['drug']] for d in drugs]; y_all = [d['tdp_class'] for d in drugs]
            s_bl = [sc[d['drug']] for d in valid]; y_bl = [d['tdp_class'] for d in valid]
            p_b4, _ = paired_boot_p(s_all, [bnet4[htag][d['drug']] for d in drugs], y_all)
            p_b3, _ = paired_boot_p(s_all, [bnet3[htag][d['drug']] for d in drugs], y_all)
            tab[arm] = dict(
                c_all28=round(c_index(s_all, y_all), 4), ci_all28=boot_c_ci(s_all, y_all),
                c_blind16=round(c_index(s_bl, y_bl), 4), ci_blind16=boot_c_ci(s_bl, y_bl),
                p_vs_bnet4_all28=p_b4, p_vs_bnet3_all28=p_b3,
                acc_all28=sum(1 for d in drugs if pred[d['drug']]==d['tdp_class']),
                acc_blind16=sum(1 for d in valid if pred[d['drug']]==d['tdp_class']),
                verapamil_pred=pred['verapamil'], verapamil_score=round(sc['verapamil'], 4),
                ranolazine_pred=pred['ranolazine'], diltiazem_pred=pred['diltiazem'],
                n_collapse=len(coll_d), collapsed_drugs=sorted(coll_d),
            )
        # Paired MC vs gKr in Paci
        av2['tables'][htag] = tab

    # Paci Blinova correlation + shortening (WO, Fridericia)
    bl_paci = {}
    for arm in ('mc', 'gkr'):
        dm_pred, dm_obs, short_rec = [], [], []
        for d in drugs:
            dn = d['drug']; dp_vals, do_vals = [], []
            for ci in (1, 2, 3, 4):
                if ('blinova', arm, dn, ci) not in paci_res or (dn, ci) not in bl_means: continue
                r = paci_res[('blinova', arm, dn, ci)]
                if r['state'] == 'beat' and not math.isnan(r['cl']) and r['cl'] > 0:
                    apdc = r['apd90'] / ((r['cl'] / 1000.0) ** (1.0 / 3.0))
                    dp_vals.append(apdc - bapdc_p)
                elif r['state'] == 'collapse':
                    dp_vals.append(2.0 * bapdc_p)
                else:
                    dp_vals.append(0.0)
                do_vals.append(bl_means[(dn, ci)])
            if dp_vals:
                mp_v, mo_v = float(np.mean(dp_vals)), float(np.mean(do_vals))
                dm_pred.append(mp_v); dm_obs.append(mo_v)
                if dn in shorteners and mp_v < -5.0:
                    short_rec.append(dn)
        rho = spearmanr(dm_pred, dm_obs)
        bl_paci[arm] = dict(
            drug_mean_rho=round(float(rho.correlation), 4), drug_mean_p=float(rho.pvalue),
            shortening_recovered=f'{len(short_rec)}/{len(shorteners)}', short_drugs=sorted(short_rec),
            verapamil_top_state=paci_res[('blinova', arm, 'verapamil', 4)]['state'],
        )
    av2['blinova_wo'] = bl_paci
    json.dump(av2, open(os.path.join(OUT_DIR, 'avenue2_paci2013_600s.json'), 'w'), indent=2)
    print('Wrote avenue2_paci2013_600s.json:', json.dumps(av2, indent=2), flush=True)

    # ================================================================
    # AVENUE 4: Monte Carlo 5-fold inter-lab IC50 noise propagation
    # ================================================================
    print('\n=== Running Avenue 4 (Monte Carlo 5-fold inter-lab IC50 noise) ===', flush=True)
    t_m0 = time.time()
    rng = np.random.default_rng(20261210)
    # 95% interval spans 5-fold: exp(+- 1.96 * sigma_ln) -> upper/lower = exp(3.92*sigma_ln) = 5 => sigma_ln = ln(5)/3.92
    # Wait: if 5-fold total span (e.g. 0.45x to 2.24x = 5x ratio between 97.5th and 2.5th pct): sigma_ln = ln(5)/3.92 = 0.4106
    # Also test broader 5-fold +/- (0.2x to 5x = 25x span, sigma_ln = ln(5)/1.96 = 0.8211)! Report BOTH!
    y_all = [d['tdp_class'] for d in drugs]
    y_bl = [d['tdp_class'] for d in valid]
    bl_idx = [i for i, d in enumerate(drugs) if d['set'] == 'validation']

    av4 = {}
    for regime, sigma_ln, desc in [
        ('fivefold_95span', math.log(5.0) / 3.92, '95% interval spans 5-fold (0.45x-2.24x, sigma_log10=0.178)'),
        ('fivefold_2sd', math.log(5.0) / 1.96, '95% interval spans 0.2x-5.0x (sigma_log10=0.357)'),
    ]:
        N_ALG = 500
        alg_res = {k: {'all28': [], 'blind16': []} for k in ('bnet4', 'bnet3', 'margin')}
        for draw in range(N_ALG):
            s_b4, s_b3, s_mg = [], [], []
            for d in drugs:
                cmax = float(d['cmax_free_nM'])
                ic_k = float(d['herg_wo_ic50_nM']) * math.exp(rng.normal(0, sigma_ln))
                h_k = float(d['herg_wo_h'])
                ic_c = num(d['ical_ic50_nM']); ic_c = ic_c * math.exp(rng.normal(0, sigma_ln)) if ic_c else None
                h_c = num(d['ical_h']) or 1.0
                ic_n = num(d['ina_ic50_nM']); ic_n = ic_n * math.exp(rng.normal(0, sigma_ln)) if ic_n else None
                h_n = num(d['ina_h']) or 1.0
                ic_nl = num(d['inal_ic50_nM']); ic_nl = ic_nl * math.exp(rng.normal(0, sigma_ln)) if ic_nl else None
                h_nl = num(d['inal_h']) or 1.0
                s_b4.append(float(np.mean([hill(m*cmax, ic_k, h_k) - hill(m*cmax, ic_c, h_c) - hill(m*cmax, ic_n, h_n) - hill(m*cmax, ic_nl, h_nl) for m in (1,2,3,4)])))
                s_b3.append(float(np.mean([hill(m*cmax, ic_k, h_k) - hill(m*cmax, ic_c, h_c) - hill(m*cmax, ic_n, h_n) for m in (1,2,3,4)])))
                s_mg.append(-math.log10(ic_k / cmax))
            for k, arr in [('bnet4', s_b4), ('bnet3', s_b3), ('margin', s_mg)]:
                alg_res[k]['all28'].append(c_index(arr, y_all))
                alg_res[k]['blind16'].append(c_index([arr[i] for i in bl_idx], y_bl))

        # ODE Monte Carlo: N_ODE = 15 full noisy panels (15 * 28 * 4 = 1,680 sims = ~120s)
        N_ODE = 15
        ode_tasks = []
        for draw in range(N_ODE):
            for d in drugs:
                dn = d['drug']; cmax = float(d['cmax_free_nM'])
                ic_k = float(d['herg_wo_ic50_nM']) * math.exp(rng.normal(0, sigma_ln))
                h_k = float(d['herg_wo_h'])
                ic_c = num(d['ical_ic50_nM']); ic_c = ic_c * math.exp(rng.normal(0, sigma_ln)) if ic_c else None
                h_c = num(d['ical_h']) or 1.0
                ic_n = num(d['ina_ic50_nM']); ic_n = ic_n * math.exp(rng.normal(0, sigma_ln)) if ic_n else None
                h_n = num(d['ina_h']) or 1.0
                for mult in (1, 2, 3, 4):
                    c = mult * cmax
                    sc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
                    ode_tasks.append(((draw, dn, mult), sc, base_sp['mdp']))
        ode_res = {}
        with ProcessPoolExecutor(max_workers=4, initializer=_init_kernik) as ex:
            for k, v in ex.map(_sim_kernik_fast, ode_tasks, chunksize=16):
                ode_res[k] = v
        k_all, k_bl = [], []
        for draw in range(N_ODE):
            arr = []
            for d in drugs:
                dn = d['drug']; vals = []
                for m in (1, 2, 3, 4):
                    r = ode_res[(draw, dn, m)]
                    if r['state'] == 'beat': vals.append((r['apd90'] - base_sp['apd90']) / base_sp['apd90'])
                    elif r['state'] == 'collapse': vals.append(ABN_RISK)
                    else: vals.append(0.0)
                arr.append(max(vals))
            k_all.append(c_index(arr, y_all))
            k_bl.append(c_index([arr[i] for i in bl_idx], y_bl))

        def summ(xs):
            return dict(
                median=round(float(np.median(xs)), 4),
                q25=round(float(np.percentile(xs, 25)), 4),
                q75=round(float(np.percentile(xs, 75)), 4),
                p05=round(float(np.percentile(xs, 5)), 4),
                p95=round(float(np.percentile(xs, 95)), 4),
            )
        av4[regime] = dict(
            desc=desc, n_alg=N_ALG, n_ode=N_ODE,
            bnet4=dict(all28=summ(alg_res['bnet4']['all28']), blind16=summ(alg_res['bnet4']['blind16'])),
            bnet3=dict(all28=summ(alg_res['bnet3']['all28']), blind16=summ(alg_res['bnet3']['blind16'])),
            margin=dict(all28=summ(alg_res['margin']['all28']), blind16=summ(alg_res['margin']['blind16'])),
            kernik_mc=dict(all28=summ(k_all), blind16=summ(k_bl)),
        )
    json.dump(av4, open(os.path.join(OUT_DIR, 'avenue4_mc_noise.json'), 'w'), indent=2)
    print(f'Wrote avenue4_mc_noise.json in {time.time()-t_m0:.1f}s:', json.dumps(av4, indent=2), flush=True)
    print(f'\nALL AVENUES COMPLETE in {time.time()-t0:.1f}s!')

if __name__ == '__main__':
    main()
