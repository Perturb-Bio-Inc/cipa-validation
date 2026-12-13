#!/usr/bin/env python3
"""Day 1 core steady-state benchmark for JPM-D-26-00335 revision.

Computes at true limit-cycle convergence (600 s pre-pacing, 8 s logging):
  Part A: 28-drug convergence audit (10, 60, 180, 600 s; plus 1200 s on top 5 drifters)
  Part B: 600 s steady-state 4-way classification benchmark (Kernik MC, Kernik gKr-only,
          plain hERG margin, Bnet 3ch & 4ch) on BOTH audited hERG tables (WO_Milnes, Manual_Hill),
          plus Alvarez Baron 2025 metabolite sensitivity (25-drug & parent+metabolite 28-drug).
          Reports threshold-free metrics (ordinal c-index, High/Low AUCs with 10k bootstrap 95% CIs,
          paired bootstrap differences, score-band likelihood ratios), QWK, 3x3 confusion matrices,
          always-Intermediate baseline, and n=12 cutpoint tie degeneracy.
  Part C: 600 s steady-state concentration-matched Blinova (2018) benchmark at exact
          Supplemental Table 2 concentrations (c1..c4 nM), with 10k paired drug bootstraps,
          Fridericia exponent sensitivity (alpha = 0, 0.2, 1/3, 0.5), deadband sensitivity
          (0, 5, 10 ms), and CCB shortening recovery.
  Part D: 600 s steady-state Lee et al. (2025) numeric benchmark (Tables S2-S4 %FPD & %FPDc)
          at both Blinova-reference doses and Cmax-ratio doses (0.1x, 1x, 10x, 100x), with
          10k paired drug bootstraps.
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
LEE_CSV = os.path.join(HERE, 'lee_tables_s2_s4.csv')
OUT_DIR = os.path.join(HERE, 'day1_results')
os.makedirs(OUT_DIR, exist_ok=True)

ABN_RISK = 2.0
CLASSES = ['Low', 'Intermediate', 'High']
CLS_IDX = {'Low': 0, 'Interm': 1, 'Intermediate': 1, 'High': 2}
PRE_SS = 600000.0
RUN_MS = 8000.0

# Alvarez Baron et al. 2025 (Clin Transl Sci 18:e70451, PMC12719398)
# Parent + major active metabolite hERG IC50 (nM) and free Cmax (nM), Hill=1 assumed where unreported
METABOLITES_AB2025 = {
    'astemizole':     dict(p_ic50=2.0,     p_cmax=0.009, m_ic50=3.8,      m_cmax=0.4),
    'risperidone':    dict(p_ic50=170.0,   p_cmax=1.1,   m_ic50=420.0,    m_cmax=9.0),
    'clarithromycin': dict(p_ic50=51300.0, p_cmax=1760., m_ic50=218200.0, m_cmax=430.0),
}

_WORKER_MODEL = None
_WORKER_BASE = None

def _init_worker():
    global _WORKER_MODEL, _WORKER_BASE
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import IPSCModel
    _WORKER_MODEL = IPSCModel()
    _WORKER_BASE = _WORKER_MODEL.biomarkers(pre_ms=PRE_SS, run_ms=RUN_MS)

def _sim_one(task):
    """task = (key, scales_dict, pre_ms, run_ms)"""
    from ipsc_cm_ap_model import extract_biomarkers
    key, scales, pre_ms, run_ms = task
    sc = {'g_Kr': 1.0, 'g_CaL': 1.0, 'g_Na': 1.0}
    sc.update(scales)
    _WORKER_MODEL.scale_conductances(sc)
    t, v = _WORKER_MODEL.simulate(pre_ms=pre_ms, run_ms=run_ms)
    bm = extract_biomarkers(t, v)
    a90 = float(bm['apd90'])
    cl = float(bm['cycle_length'])
    mdp = float(bm['mdp'])
    mean_v = float(np.mean(v))
    repol_fail = bool(bm['repol_failure'])
    if not math.isnan(a90):
        state = 'beat'
    elif (mean_v > _WORKER_BASE['mdp'] + 20.0) or repol_fail:
        state = 'collapse'
    else:
        state = 'quiescent'
    return key, dict(apd90=a90, cl=cl, mdp=mdp, state=state, mean_v=mean_v)

def hill_block(c, ic50, h):
    if ic50 is None or ic50 <= 0 or c <= 0:
        return 0.0
    return 1.0 / (1.0 + (ic50 / c) ** h)

def num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None

def rate_corr(apd90, cl_ms, alpha):
    if alpha == 0.0:
        return apd90
    return apd90 / ((cl_ms / 1000.0) ** alpha)

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))

def ordinal_metrics(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray([CLS_IDX[c] for c in labels])
    def bin_auc(pos_m, neg_m):
        p, n = s[pos_m], s[neg_m]
        if len(p) == 0 or len(n) == 0:
            return float('nan')
        return float(np.mean((p[:, None] > n[None, :]).astype(float) + 0.5 * (p[:, None] == n[None, :])))
    pairs = [(i, j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    c_idx = float(np.mean([1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0) for i, j in pairs]))
    return dict(
        c_index=c_idx,
        high_vs_rest=bin_auc(y == 2, y < 2),
        low_vs_rest=bin_auc(y > 0, y == 0),
        high_vs_low=bin_auc(y == 2, y == 0),
    )

def boot_ordinal(scores_dict, drugs, nboot=10000, seed=20261210):
    """Bootstrap 95% CIs for ordinal metrics AND paired differences vs Kernik_MC."""
    rng = np.random.default_rng(seed)
    n = len(drugs)
    y = np.array([CLS_IDX[d['tdp_class']] for d in drugs])
    names = list(scores_dict.keys())
    arrs = {k: np.array([scores_dict[k][d['drug']] for d in drugs], float) for k in names}
    samples = rng.choice(n, size=(nboot, n), replace=True)
    res = {}
    boot_c = {k: np.empty(nboot) for k in names}
    boot_h = {k: np.empty(nboot) for k in names}
    boot_l = {k: np.empty(nboot) for k in names}
    for b in range(nboot):
        idx = samples[b]
        yb = y[idx]
        # precompute pair masks
        gt = yb[:, None] > yb[None, :]
        n_gt = gt.sum()
        h_pos, h_neg = (yb == 2), (yb < 2)
        l_pos, l_neg = (yb > 0), (yb == 0)
        for k in names:
            sb = arrs[k][idx]
            if n_gt > 0:
                comp = (sb[:, None] > sb[None, :]).astype(float) + 0.5 * (sb[:, None] == sb[None, :])
                boot_c[k][b] = comp[gt].mean()
            else:
                boot_c[k][b] = np.nan
            if h_pos.any() and h_neg.any():
                p, q = sb[h_pos], sb[h_neg]
                boot_h[k][b] = ((p[:, None] > q[None, :]).astype(float) + 0.5 * (p[:, None] == q[None, :])).mean()
            else:
                boot_h[k][b] = np.nan
            if l_pos.any() and l_neg.any():
                p, q = sb[l_pos], sb[l_neg]
                boot_l[k][b] = ((p[:, None] > q[None, :]).astype(float) + 0.5 * (p[:, None] == q[None, :])).mean()
            else:
                boot_l[k][b] = np.nan

    for k in names:
        obs = ordinal_metrics([arrs[k][i] for i in range(n)], [d['tdp_class'] for d in drugs])
        def ci(arr):
            v = arr[~np.isnan(arr)]
            lo, hi = np.percentile(v, [2.5, 97.5])
            return [round(float(lo), 4), round(float(hi), 4)]
        res[k] = dict(
            c_index=round(obs['c_index'], 4), c_index_ci=ci(boot_c[k]),
            high_vs_rest=round(obs['high_vs_rest'], 4), high_vs_rest_ci=ci(boot_h[k]),
            low_vs_rest=round(obs['low_vs_rest'], 4), low_vs_rest_ci=ci(boot_l[k]),
            high_vs_low=round(obs['high_vs_low'], 4),
        )
    # Paired differences vs Kernik_MC on c_index
    paired = {}
    ref_k = 'Kernik_MC'
    if ref_k in names:
        for k in names:
            if k == ref_k: continue
            diff = boot_c[ref_k] - boot_c[k]
            diff = diff[~np.isnan(diff)]
            obs_d = res[ref_k]['c_index'] - res[k]['c_index']
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p = min(1.0, 2.0 * min(float(np.mean(diff <= 0)), float(np.mean(diff >= 0))))
            paired[f'{ref_k}_minus_{k}'] = dict(obs=round(obs_d, 4), ci=[round(float(lo), 4), round(float(hi), 4)], p=round(p, 4))
    return res, paired

def qwk(y_true, y_pred):
    yt = np.asarray(y_true, int); yp = np.asarray(y_pred, int)
    n = len(yt)
    O = np.zeros((3, 3), float)
    for a, b in zip(yt, yp): O[a, b] += 1
    O /= n
    W = np.array([[((i - j) ** 2) / 4.0 for j in range(3)] for i in range(3)])
    E = np.outer(O.sum(1), O.sum(0))
    den = (W * E).sum()
    return 1.0 - (W * O).sum() / den if den > 0 else 0.0

def fit_all_cuts(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray([CLS_IDX[c] for c in labels])
    cand = np.unique(s)
    mids = [-np.inf] + [float((cand[i] + cand[i + 1]) / 2.0) for i in range(len(cand) - 1)]
    cuts = sorted(set(mids + [float(c) for c in cand]))
    best_acc, opts = -1.0, []
    for i in range(len(cuts)):
        for j in range(i, len(cuts)):
            lo, hi = cuts[i], cuts[j]
            pred = np.where(s <= lo, 0, np.where(s <= hi, 1, 2))
            acc = float(np.mean(pred == y))
            if acc > best_acc + 1e-12:
                best_acc, opts = acc, [(lo, hi)]
            elif abs(acc - best_acc) <= 1e-12:
                opts.append((lo, hi))
    return best_acc, opts

def band_likelihood_ratios(scores, labels):
    """3 tertile score bands: LR for High-vs-rest and Low-vs-rest (Deeks & Altman 2004)."""
    s = np.asarray(scores, float)
    y = np.asarray([CLS_IDX[c] for c in labels])
    q1, q2 = np.quantile(s, [1/3, 2/3])
    bands = [('Low_band', s <= q1), ('Mid_band', (s > q1) & (s <= q2)), ('High_band', s > q2)]
    out = {'tertile_bounds': [round(float(q1), 4), round(float(q2), 4)], 'bands': {}}
    n_h, n_nh = (y == 2).sum(), (y < 2).sum()
    n_l, n_nl = (y == 0).sum(), (y > 0).sum()
    for name, mask in bands:
        h_in = int((mask & (y == 2)).sum()); nh_in = int((mask & (y < 2)).sum())
        l_in = int((mask & (y == 0)).sum()); nl_in = int((mask & (y > 0)).sum())
        lr_h = ((h_in / n_h) / (nh_in / n_nh)) if (nh_in > 0 and n_h > 0) else (float('inf') if h_in > 0 else 0.0)
        lr_l = ((l_in / n_l) / (nl_in / n_nl)) if (nl_in > 0 and n_l > 0) else (float('inf') if l_in > 0 else 0.0)
        out['bands'][name] = dict(
            n=int(mask.sum()), counts_LIH=[l_in, int((mask & (y == 1)).sum()), h_in],
            LR_high=round(lr_h, 3) if math.isfinite(lr_h) else 'inf',
            LR_low=round(lr_l, 3) if math.isfinite(lr_l) else 'inf',
        )
    return out

def load_blinova():
    wb = openpyxl.load_workbook(BLINOVA_XLSX, read_only=True)
    ws = wb['Sheet1']
    it = ws.iter_rows(values_only=True)
    hdr = next(it)
    di = {n: i for i, n in enumerate(hdr)}
    fix = {'d,l sotalol': 'sotalol', 'd,l,sotalol': 'sotalol'}
    meas = collections.defaultdict(list)
    ead = collections.defaultdict(list)
    for r in it:
        d = fix.get(str(r[di['Drug_Name']]).strip().lower(), str(r[di['Drug_Name']]).strip().lower())
        lvl = r[di['conc']]; dd = r[di['ddFPDc']]; e = r[di['EAD']]
        if lvl is not None and dd is not None:
            try:
                meas[(d, int(lvl))].append(float(dd))
                if e is not None: ead[(d, int(lvl))].append(int(e))
            except (TypeError, ValueError):
                pass
    return {k: float(np.median(v)) for k, v in meas.items()}, {k: float(np.mean(v)) for k, v in ead.items()}

def load_lee():
    out = {}
    for r in csv.DictReader(open(LEE_CSV)):
        d = r['drug'].lower()
        ser = r['series']
        lvl = r['level']
        out[(d, ser, lvl)] = dict(
            conc_nM=float(r['conc_nM']),
            fpd_pct=None if r['fpd_pct'] == '' else float(r['fpd_pct']),
            fpdc_pct=None if r['fpdc_pct'] == '' else float(r['fpdc_pct']),
            bp_pct=None if r['bp_pct'] == '' else float(r['bp_pct']),
            qs=int(r['qs']),
        )
    return out

def paired_boot_rho(x_a, x_b, y, nboot=10000, seed=42):
    rng = np.random.default_rng(seed)
    xa, xb, yy = np.asarray(x_a, float), np.asarray(x_b, float), np.asarray(y, float)
    n = len(yy)
    obs_a = float(spearmanr(xa, yy).correlation)
    obs_b = float(spearmanr(xb, yy).correlation)
    obs = obs_a - obs_b
    idx = rng.choice(n, size=(nboot, n), replace=True)
    diffs = np.empty(nboot)
    for i in range(nboot):
        s = idx[i]
        diffs[i] = spearmanr(xa[s], yy[s]).correlation - spearmanr(xb[s], yy[s]).correlation
    diffs = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
    return dict(rho_a=round(obs_a, 4), rho_b=round(obs_b, 4), obs=round(obs, 4),
                ci=[round(float(lo), 4), round(float(hi), 4)], p=round(p, 4))

def main():
    t_start = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    assert len(drugs) == 28
    blin_med, blin_ead = load_blinova()
    lee = load_lee()

    # Baseline at 10s, 60s, 180s, 600s, 1200s
    from ipsc_cm_ap_model import IPSCModel
    m0 = IPSCModel()
    base_ss = m0.biomarkers(pre_ms=PRE_SS, run_ms=RUN_MS)
    ba, bcl, bmdp = float(base_ss['apd90']), float(base_ss['cycle_length']), float(base_ss['mdp'])
    bc = rate_corr(ba, bcl, 1/3)
    print(f'Baseline (600s): APD90={ba:.3f} ms, CL={bcl:.3f} ms, APD90c={bc:.3f} ms, MDP={bmdp:.3f} mV', flush=True)

    # Build ALL simulation tasks and execute in parallel across 4 workers
    tasks = []

    # --- PART A tasks: convergence audit at 4x Cmax (WO_Milnes MC) for 10, 60, 180, 600 s ---
    for d in drugs:
        dn = d['drug']
        c4 = 4.0 * float(d['cmax_free_nM'])
        sc = {
            'g_Kr': 1.0 - hill_block(c4, float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])),
            'g_CaL': 1.0 - hill_block(c4, num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0),
            'g_Na': 1.0 - hill_block(c4, num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0),
        }
        for pre in (10000.0, 60000.0, 180000.0, 600000.0):
            tasks.append((('conv', dn, int(pre // 1000)), sc, pre, RUN_MS))

    # --- PART B tasks: 1-4x Cmax at 600s for WO & MAN (MC and gKr) + AB2025 metabolites ---
    for d in drugs:
        dn = d['drug']
        cmax = float(d['cmax_free_nM'])
        ic_cal, h_cal = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_na, h_na = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for htab, ic_k, h_k in [
            ('WO', float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])),
            ('MAN', float(d['herg_man_ic50_nM']), float(d['herg_man_h'])),
        ]:
            for mult in (1, 2, 3, 4):
                c = mult * cmax
                gk = 1.0 - hill_block(c, ic_k, h_k)
                gcal = 1.0 - hill_block(c, ic_cal, h_cal)
                gna = 1.0 - hill_block(c, ic_na, h_na)
                tasks.append((('cls', htab, 'MC', dn, mult), {'g_Kr': gk, 'g_CaL': gcal, 'g_Na': gna}, PRE_SS, RUN_MS))
                tasks.append((('cls', htab, 'gKr', dn, mult), {'g_Kr': gk}, PRE_SS, RUN_MS))
        # AB2025 parent + metabolite combined hERG block at 1-4x clinical free Cmax
        if dn in METABOLITES_AB2025:
            mp = METABOLITES_AB2025[dn]
            for mult in (1, 2, 3, 4):
                bp = hill_block(mult * mp['p_cmax'], mp['p_ic50'], 1.0)
                bm_h = hill_block(mult * mp['m_cmax'], mp['m_ic50'], 1.0)
                gk_comb = (1.0 - bp) * (1.0 - bm_h)
                c_p = mult * mp['p_cmax']
                gcal = 1.0 - hill_block(c_p, ic_cal, h_cal)
                gna = 1.0 - hill_block(c_p, ic_na, h_na)
                tasks.append((('metab', 'MC', dn, mult), {'g_Kr': gk_comb, 'g_CaL': gcal, 'g_Na': gna}, PRE_SS, RUN_MS))
                tasks.append((('metab', 'gKr', dn, mult), {'g_Kr': gk_comb}, PRE_SS, RUN_MS))

    # --- PART C tasks: Blinova TRUE concentrations (c1..c4 nM) at 600s for WO & MAN (MC and gKr) ---
    for d in drugs:
        dn = d['drug']
        ic_cal, h_cal = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_na, h_na = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for htab, ic_k, h_k in [
            ('WO', float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])),
            ('MAN', float(d['herg_man_ic50_nM']), float(d['herg_man_h'])),
        ]:
            for lvl in (1, 2, 3, 4):
                c = float(d[f'blinova_c{lvl}_nM'])
                gk = 1.0 - hill_block(c, ic_k, h_k)
                gcal = 1.0 - hill_block(c, ic_cal, h_cal)
                gna = 1.0 - hill_block(c, ic_na, h_na)
                tasks.append((('blin', htab, 'MC', dn, lvl), {'g_Kr': gk, 'g_CaL': gcal, 'g_Na': gna}, PRE_SS, RUN_MS))
                tasks.append((('blin', htab, 'gKr', dn, lvl), {'g_Kr': gk}, PRE_SS, RUN_MS))

    # --- PART D tasks: Lee Cmax-ratio doses (0.1x, 1x, 10x, 100x using Lee's printed conc_nM) at 600s ---
    for d in drugs:
        dn = d['drug']
        ic_cal, h_cal = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_na, h_na = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for htab, ic_k, h_k in [
            ('WO', float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])),
            ('MAN', float(d['herg_man_ic50_nM']), float(d['herg_man_h'])),
        ]:
            for lvl in ('0.1', '1', '10', '100'):
                c = lee[(dn, 'cmax', lvl)]['conc_nM']
                gk = 1.0 - hill_block(c, ic_k, h_k)
                gcal = 1.0 - hill_block(c, ic_cal, h_cal)
                gna = 1.0 - hill_block(c, ic_na, h_na)
                tasks.append((('lee_cmax', htab, 'MC', dn, lvl), {'g_Kr': gk, 'g_CaL': gcal, 'g_Na': gna}, PRE_SS, RUN_MS))
                tasks.append((('lee_cmax', htab, 'gKr', dn, lvl), {'g_Kr': gk}, PRE_SS, RUN_MS))

    print(f'Launching {len(tasks)} steady-state simulations across 4 workers...', flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as ex:
        for k, v in ex.map(_sim_one, tasks, chunksize=8):
            results[k] = v
    print(f'Completed {len(tasks)} simulations in {time.time() - t_start:.1f} s', flush=True)

    # ================= PART A: CONVERGENCE AUDIT =================
    conv_rows = []
    for d in drugs:
        dn = d['drug']
        r10 = results[('conv', dn, 10)]
        r60 = results[('conv', dn, 60)]
        r180 = results[('conv', dn, 180)]
        r600 = results[('conv', dn, 600)]
        def get_dc(r):
            return (rate_corr(r['apd90'], r['cl'], 1/3) - bc) if r['state'] == 'beat' else float('nan')
        drift_apd = (r600['apd90'] - r10['apd90']) if (r600['state'] == 'beat' and r10['state'] == 'beat') else float('nan')
        drift_cl = (r600['cl'] - r10['cl']) if (r600['state'] == 'beat' and r10['state'] == 'beat') else float('nan')
        drift_dc = (get_dc(r600) - get_dc(r10)) if (r600['state'] == 'beat' and r10['state'] == 'beat') else float('nan')
        conv_rows.append(dict(
            drug=dn, tdp_class=d['tdp_class'],
            state_10s=r10['state'], state_600s=r600['state'],
            apd90_10s=None if math.isnan(r10['apd90']) else round(r10['apd90'], 2),
            apd90_60s=None if math.isnan(r60['apd90']) else round(r60['apd90'], 2),
            apd90_180s=None if math.isnan(r180['apd90']) else round(r180['apd90'], 2),
            apd90_600s=None if math.isnan(r600['apd90']) else round(r600['apd90'], 2),
            cl_10s=None if math.isnan(r10['cl']) else round(r10['cl'], 2),
            cl_600s=None if math.isnan(r600['cl']) else round(r600['cl'], 2),
            drift_apd90_ms=None if math.isnan(drift_apd) else round(drift_apd, 2),
            drift_cl_ms=None if math.isnan(drift_cl) else round(drift_cl, 2),
            drift_apd90c_ms=None if math.isnan(drift_dc) else round(drift_dc, 2),
        ))
    # 1200s check on top 5 beating drifters
    drifters = sorted([r for r in conv_rows if r['drift_apd90c_ms'] is not None],
                      key=lambda x: abs(x['drift_apd90c_ms']), reverse=True)[:5]
    check1200 = []
    for dr in drifters:
        dn = dr['drug']
        d = [x for x in drugs if x['drug'] == dn][0]
        c4 = 4.0 * float(d['cmax_free_nM'])
        sc = {
            'g_Kr': 1.0 - hill_block(c4, float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])),
            'g_CaL': 1.0 - hill_block(c4, num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0),
            'g_Na': 1.0 - hill_block(c4, num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0),
        }
        m0.scale_conductances(sc)
        bm12 = m0.biomarkers(pre_ms=1200000.0, run_ms=RUN_MS)
        check1200.append(dict(
            drug=dn, apd90_600s=dr['apd90_600s'], apd90_1200s=round(float(bm12['apd90']), 2),
            diff_600_1200_ms=round(float(bm12['apd90']) - dr['apd90_600s'], 3),
            cl_600s=dr['cl_600s'], cl_1200s=round(float(bm12['cycle_length']), 2),
        ))
    with open(os.path.join(OUT_DIR, 'convergence_audit.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(conv_rows[0].keys()))
        w.writeheader(); w.writerows(conv_rows)
    json.dump(dict(baseline_600s=dict(apd90=round(ba,3), cl=round(bcl,3), apd90c=round(bc,3), mdp=round(bmdp,3)),
                   top5_1200s_check=check1200,
                   n_state_changed=sum(1 for r in conv_rows if r['state_10s'] != r['state_600s']),
                   state_changed=[r['drug'] for r in conv_rows if r['state_10s'] != r['state_600s']],
                   max_abs_apd90_drift=max(abs(r['drift_apd90_ms']) for r in conv_rows if r['drift_apd90_ms'] is not None),
                   max_abs_apd90c_drift=max(abs(r['drift_apd90c_ms']) for r in conv_rows if r['drift_apd90c_ms'] is not None),
                   n_drift_gt_5ms=sum(1 for r in conv_rows if r['drift_apd90c_ms'] is not None and abs(r['drift_apd90c_ms']) > 5.0)),
              open(os.path.join(OUT_DIR, 'convergence_summary.json'), 'w'), indent=2)

    # ================= PART B: 600s 4-WAY CLASSIFICATION BENCHMARK =================
    def risk_from_sim(r):
        if r['state'] == 'beat': return (r['apd90'] - ba) / ba
        if r['state'] == 'collapse': return ABN_RISK
        return 0.0

    train = [d for d in drugs if d['set'] == 'training']
    valid = [d for d in drugs if d['set'] == 'validation']
    drugs_no_metab = [d for d in drugs if d['drug'] not in METABOLITES_AB2025]
    valid_no_metab = [d for d in valid if d['drug'] not in METABOLITES_AB2025]

    cls_out = {}
    for htab in ('WO', 'MAN'):
        ic_col, h_col = ('herg_wo_ic50_nM', 'herg_wo_h') if htab == 'WO' else ('herg_man_ic50_nM', 'herg_man_h')
        scores = {k: {} for k in ('Kernik_MC', 'Kernik_gKr', 'Plain_Margin', 'Bnet_3ch', 'Bnet_4ch')}
        for d in drugs:
            dn = d['drug']
            cmax = float(d['cmax_free_nM'])
            ic_k, h_k = float(d[ic_col]), float(d[h_col])
            ic_cal, h_cal = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            ic_na, h_na = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            ic_nal, h_nal = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
            scores['Kernik_MC'][dn] = max(risk_from_sim(results[('cls', htab, 'MC', dn, m)]) for m in (1,2,3,4))
            scores['Kernik_gKr'][dn] = max(risk_from_sim(results[('cls', htab, 'gKr', dn, m)]) for m in (1,2,3,4))
            scores['Plain_Margin'][dn] = -math.log10(ic_k / cmax)
            b3, b4 = [], []
            for m in (1,2,3,4):
                c = m * cmax
                bk = hill_block(c, ic_k, h_k)
                bcal = hill_block(c, ic_cal, h_cal)
                bna = hill_block(c, ic_na, h_na)
                bnal = hill_block(c, ic_nal, h_nal)
                b3.append(bk - bcal - bna)
                b4.append(bk - bcal - bna - bnal)
            scores['Bnet_3ch'][dn] = float(np.mean(b3))
            scores['Bnet_4ch'][dn] = float(np.mean(b4))

        # Threshold-free all-28 & blind-16 + paired bootstraps
        ord_all, pair_all = boot_ordinal(scores, drugs)
        ord_val, pair_val = boot_ordinal(scores, valid)
        ord_25, pair_25 = boot_ordinal(scores, drugs_no_metab)
        ord_v13, pair_v13 = boot_ordinal(scores, valid_no_metab)

        # AB2025 parent+metabolite adjusted 28-drug scores
        scores_ab = {k: dict(v) for k, v in scores.items()}
        for dn, mp in METABOLITES_AB2025.items():
            d = [x for x in drugs if x['drug'] == dn][0]
            ic_cal, h_cal = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            ic_na, h_na = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            ic_nal, h_nal = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
            scores_ab['Kernik_MC'][dn] = max(risk_from_sim(results[('metab', 'MC', dn, m)]) for m in (1,2,3,4))
            scores_ab['Kernik_gKr'][dn] = max(risk_from_sim(results[('metab', 'gKr', dn, m)]) for m in (1,2,3,4))
            # Effective combined margin: -log10(1 / (p_cmax/p_ic50 + m_cmax/m_ic50))
            eff_ratio = mp['p_cmax'] / mp['p_ic50'] + mp['m_cmax'] / mp['m_ic50']
            scores_ab['Plain_Margin'][dn] = math.log10(eff_ratio)
            b3, b4 = [], []
            for m in (1,2,3,4):
                bk = 1.0 - (1.0 - hill_block(m*mp['p_cmax'], mp['p_ic50'], 1.0))*(1.0 - hill_block(m*mp['m_cmax'], mp['m_ic50'], 1.0))
                bcal = hill_block(m*mp['p_cmax'], ic_cal, h_cal)
                bna = hill_block(m*mp['p_cmax'], ic_na, h_na)
                bnal = hill_block(m*mp['p_cmax'], ic_nal, h_nal)
                b3.append(bk - bcal - bna); b4.append(bk - bcal - bna - bnal)
            scores_ab['Bnet_3ch'][dn] = float(np.mean(b3))
            scores_ab['Bnet_4ch'][dn] = float(np.mean(b4))
        ord_ab_all, pair_ab_all = boot_ordinal(scores_ab, drugs)
        ord_ab_val, pair_ab_val = boot_ordinal(scores_ab, valid)

        # Fitted cuts + tie degeneracy + QWK + 3x3 confusion + LRs
        fitted = {}
        lrs = {}
        for k, sc in scores.items():
            _, opts = fit_all_cuts([sc[d['drug']] for d in train], [d['tdp_class'] for d in train])
            c0 = opts[0]
            def ev(sub, cuts):
                yt = [CLS_IDX[d['tdp_class']] for d in sub]
                yp = [int(0 if sc[d['drug']] <= cuts[0] else (1 if sc[d['drug']] <= cuts[1] else 2)) for d in sub]
                M = np.zeros((3, 3), int)
                for a, b in zip(yt, yp): M[a, b] += 1
                return dict(acc=int(sum(a == b for a, b in zip(yt, yp))), n=len(sub),
                            qwk=round(qwk(yt, yp), 4), confusion=M.tolist())
            va_accs = [sum((0 if sc[d['drug']]<=oc[0] else (1 if sc[d['drug']]<=oc[1] else 2))==CLS_IDX[d['tdp_class']] for d in valid) for oc in opts]
            all_accs = [sum((0 if sc[d['drug']]<=oc[0] else (1 if sc[d['drug']]<=oc[1] else 2))==CLS_IDX[d['tdp_class']] for d in drugs) for oc in opts]
            fitted[k] = dict(
                first_cuts=[round(c0[0], 4), round(c0[1], 4)],
                n_tied_train_optima=len(opts),
                valid_acc_range=[min(va_accs), max(va_accs)],
                all_acc_range=[min(all_accs), max(all_accs)],
                train=ev(train, c0), valid=ev(valid, c0), all=ev(drugs, c0),
            )
            lrs[k] = band_likelihood_ratios([sc[d['drug']] for d in drugs], [d['tdp_class'] for d in drugs])

        cls_out[htab] = dict(
            threshold_free_all28=ord_all, paired_all28=pair_all,
            threshold_free_blind16=ord_val, paired_blind16=pair_val,
            threshold_free_no_metab25=ord_25, paired_no_metab25=pair_25,
            threshold_free_no_metab_blind13=ord_v13, paired_no_metab_blind13=pair_v13,
            threshold_free_ab2025_all28=ord_ab_all, paired_ab2025_all28=pair_ab_all,
            threshold_free_ab2025_blind16=ord_ab_val, paired_ab2025_blind16=pair_ab_val,
            fitted_first_opt=fitted, likelihood_ratios_all28=lrs,
            trivial_always_intermediate=dict(train='4/12', blind='7/16', all='11/28', qwk=0.0),
        )
    json.dump(cls_out, open(os.path.join(OUT_DIR, 'classification_600s.json'), 'w'), indent=2)

    # ================= PART C: BLINOVA TRUE-CONCENTRATION 600s BENCHMARK =================
    dnames = sorted(d['drug'] for d in drugs)
    dmap = {d['drug']: d for d in drugs}
    blin_out = {}
    for htab in ('WO', 'MAN'):
        ic_col, h_col = ('herg_wo_ic50_nM', 'herg_wo_h') if htab == 'WO' else ('herg_man_ic50_nM', 'herg_man_h')
        tab_res = {}
        # Exponent sensitivity: alpha in (0.0, 0.2, 1/3, 0.5)
        exp_res = {}
        for alpha in (0.0, 0.2, 1.0/3.0, 0.5):
            base_a = rate_corr(ba, bcl, alpha)
            def delta_val(r):
                if r['state'] == 'beat': return rate_corr(r['apd90'], r['cl'], alpha) - base_a
                if r['state'] == 'collapse': return ABN_RISK * base_a
                return 0.0
            # Build 28x4 arrays
            mc_mat = {dn: [delta_val(results[('blin', htab, 'MC', dn, lvl)]) for lvl in (1,2,3,4)] for dn in dnames}
            gk_mat = {dn: [delta_val(results[('blin', htab, 'gKr', dn, lvl)]) for lvl in (1,2,3,4)] for dn in dnames}
            yy_mat = {dn: [blin_med[(dn, lvl)] for lvl in (1,2,3,4)] for dn in dnames}
            # Also Bnet_3ch at Blinova's exact concentrations & plain margin
            bn_mat = {}
            for dn in dnames:
                d = dmap[dn]
                ic_k, h_k = float(d[ic_col]), float(d[h_col])
                ic_cal, h_cal = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
                ic_na, h_na = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
                bn_mat[dn] = [hill_block(float(d[f'blinova_c{lvl}_nM']), ic_k, h_k)
                              - hill_block(float(d[f'blinova_c{lvl}_nM']), ic_cal, h_cal)
                              - hill_block(float(d[f'blinova_c{lvl}_nM']), ic_na, h_na)
                              for lvl in (1,2,3,4)]
            marg_vec = [-math.log10(float(dmap[dn][ic_col]) / float(dmap[dn]['cmax_free_nM'])) for dn in dnames]

            mc_mean = [float(np.mean(mc_mat[dn])) for dn in dnames]
            gk_mean = [float(np.mean(gk_mat[dn])) for dn in dnames]
            bn_mean = [float(np.mean(bn_mat[dn])) for dn in dnames]
            yy_mean = [float(np.mean(yy_mat[dn])) for dn in dnames]
            # Per-drug max (at argmax |measured| or max signed measured)
            mc_max = [mc_mat[dn][int(np.argmax(yy_mat[dn]))] for dn in dnames]
            gk_max = [gk_mat[dn][int(np.argmax(yy_mat[dn]))] for dn in dnames]
            yy_max = [max(yy_mat[dn]) for dn in dnames]

            # Per-dose correlations
            pd_mc = {lvl: round(float(spearmanr([mc_mat[dn][lvl-1] for dn in dnames], [yy_mat[dn][lvl-1] for dn in dnames]).correlation), 4) for lvl in (1,2,3,4)}
            pd_gk = {lvl: round(float(spearmanr([gk_mat[dn][lvl-1] for dn in dnames], [yy_mat[dn][lvl-1] for dn in dnames]).correlation), 4) for lvl in (1,2,3,4)}
            pd_bn = {lvl: round(float(spearmanr([bn_mat[dn][lvl-1] for dn in dnames], [yy_mat[dn][lvl-1] for dn in dnames]).correlation), 4) for lvl in (1,2,3,4)}
            # Pooled & beat-only
            all_mc = [mc_mat[dn][i] for dn in dnames for i in range(4)]
            all_gk = [gk_mat[dn][i] for dn in dnames for i in range(4)]
            all_yy = [yy_mat[dn][i] for dn in dnames for i in range(4)]
            beat_mc = [(mc_mat[dn][i], yy_mat[dn][i]) for dn in dnames for i in range(4) if results[('blin', htab, 'MC', dn, i+1)]['state'] == 'beat']
            beat_gk = [(gk_mat[dn][i], yy_mat[dn][i]) for dn in dnames for i in range(4) if results[('blin', htab, 'gKr', dn, i+1)]['state'] == 'beat']

            # Paired bootstraps over 28 drugs
            boot_mc_gk = paired_boot_rho(mc_mean, gk_mean, yy_mean)
            boot_mc_bn = paired_boot_rho(mc_mean, bn_mean, yy_mean)
            boot_mc_mg = paired_boot_rho(mc_mean, marg_vec, yy_mean)
            boot_per_dose = {lvl: paired_boot_rho([mc_mat[dn][lvl-1] for dn in dnames],
                                                  [gk_mat[dn][lvl-1] for dn in dnames],
                                                  [yy_mat[dn][lvl-1] for dn in dnames]) for lvl in (1,2,3,4)}
            # Direction & shortening (per drug mean)
            sh_idx = [i for i, yv in enumerate(yy_mean) if yv < 0]
            mc_sh = [dnames[i] for i in sh_idx if mc_mean[i] < 0]
            gk_sh = [dnames[i] for i in sh_idx if gk_mean[i] < 0]
            mc_all_neg = [dnames[i] for i in range(28) if mc_mean[i] < 0]
            a_ok = [np.sign(mc_mean[i]) == np.sign(yy_mean[i]) for i in range(28)]
            b_ok = [np.sign(gk_mean[i]) == np.sign(yy_mean[i]) for i in range(28)]
            ab = sum(1 for i in range(28) if a_ok[i] and not b_ok[i])
            ba_c = sum(1 for i in range(28) if b_ok[i] and not a_ok[i])

            # Deadband sensitivity on 112 points (0, 5, 10 ms measured-side and two-sided)
            deadband = {}
            for db in (0.0, 5.0, 10.0):
                ms_pts = [(all_mc[i], all_gk[i], all_yy[i]) for i in range(112) if abs(all_yy[i]) >= db]
                ts_pts = [(all_mc[i], all_gk[i], all_yy[i]) for i in range(112) if abs(all_yy[i]) >= db and abs(all_mc[i]) >= db]
                deadband[f'{int(db)}ms'] = dict(
                    measured_side_n=len(ms_pts),
                    mc_ms_ok=sum(1 for m, g, yv in ms_pts if np.sign(m) == np.sign(yv)),
                    gk_ms_ok=sum(1 for m, g, yv in ms_pts if np.sign(g) == np.sign(yv)),
                    two_sided_n=len(ts_pts),
                    mc_ts_ok=sum(1 for m, g, yv in ts_pts if np.sign(m) == np.sign(yv)),
                )

            # Verapamil + CCB spot check at true Blinova concentrations
            ccb_detail = {}
            for dn in ('verapamil', 'diltiazem', 'nifedipine', 'nitrendipine'):
                ccb_detail[dn] = dict(
                    concs_nM=[float(dmap[dn][f'blinova_c{l}_nM']) for l in (1,2,3,4)],
                    blinova_ms=[round(x, 1) for x in yy_mat[dn]],
                    mc_ms=[round(x, 1) for x in mc_mat[dn]],
                    mc_states=[results[('blin', htab, 'MC', dn, l)]['state'] for l in (1,2,3,4)],
                    gkr_ms=[round(x, 1) for x in gk_mat[dn]],
                )

            exp_res[f'alpha_{alpha:.3f}'] = dict(
                rho_pooled_112=round(float(spearmanr(all_mc, all_yy).correlation), 4),
                rho_pooled_gkr=round(float(spearmanr(all_gk, all_yy).correlation), 4),
                rho_beat_mc=round(float(spearmanr([p[0] for p in beat_mc], [p[1] for p in beat_mc]).correlation), 4),
                n_beat_mc=len(beat_mc),
                rho_beat_gkr=round(float(spearmanr([p[0] for p in beat_gk], [p[1] for p in beat_gk]).correlation), 4),
                n_beat_gkr=len(beat_gk),
                rho_drug_mean_mc=boot_mc_gk['rho_a'], rho_drug_mean_gkr=boot_mc_gk['rho_b'],
                rho_drug_mean_bnet=boot_mc_bn['rho_b'], rho_drug_mean_margin=boot_mc_mg['rho_b'],
                rho_drug_max_mc=round(float(spearmanr(mc_max, yy_max).correlation), 4),
                rho_drug_max_gkr=round(float(spearmanr(gk_max, yy_max).correlation), 4),
                per_dose_mc=pd_mc, per_dose_gkr=pd_gk, per_dose_bnet=pd_bn,
                boot_mc_minus_gkr=boot_mc_gk, boot_mc_minus_bnet=boot_mc_bn, boot_mc_minus_margin=boot_mc_mg,
                boot_per_dose_mc_minus_gkr=boot_per_dose,
                per_drug_dir_mc=f'{sum(a_ok)}/28', per_drug_dir_gkr=f'{sum(b_ok)}/28',
                dir_mcnemar=dict(mc_only=ab, gkr_only=ba_c, p=round(mcnemar_exact(ab, ba_c), 4)),
                shortening_mc=f'{len(mc_sh)}/{len(sh_idx)}', shortening_mc_drugs=mc_sh,
                shortening_gkr=f'{len(gk_sh)}/{len(sh_idx)}', all_neg_mc=mc_all_neg,
                deadband=deadband, ccb_detail=ccb_detail,
            )
        blin_out[htab] = exp_res
    json.dump(blin_out, open(os.path.join(OUT_DIR, 'blinova_600s_matched.json'), 'w'), indent=2)

    # ================= PART D: LEE (2025) NUMERIC TABLES S2-S4 BENCHMARK =================
    lee_out = {}
    for htab in ('WO', 'MAN'):
        tab_l = {}
        # 1. Lee Blinova-dose series (comparing against our exact Blinova-dose sims!)
        for series_name, levels, sim_tag in [
            ('blinova_doses', [1, 2, 3, 4], 'blin'),
            ('cmax_ratios', ['0.1', '1', '10', '100'], 'lee_cmax'),
        ]:
            ser_res = {}
            for alpha, lee_field, label in [(0.0, 'fpd_pct', 'uncorrected_FPD'), (1.0/3.0, 'fpdc_pct', 'fridericia_FPDc')]:
                base_a = rate_corr(ba, bcl, alpha)
                def pct_val(r):
                    if r['state'] == 'beat': return 100.0 * (rate_corr(r['apd90'], r['cl'], alpha) - base_a) / base_a
                    if r['state'] == 'collapse': return 100.0 * ABN_RISK
                    return 0.0
                # Non-quiescent on Lee side (qs == 0)
                by_drug_mc, by_drug_gk, by_drug_y = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
                per_lvl = {}
                all_mc_l, all_gk_l, all_y_l = [], [], []
                for lvl in levels:
                    xs_mc, xs_gk, ys = [], [], []
                    for dn in dnames:
                        lrow = lee[(dn, 'blinova' if sim_tag == 'blin' else 'cmax', str(lvl))]
                        if lrow['qs'] == 1 or lrow[lee_field] is None:
                            continue
                        rm = results[(sim_tag, htab, 'MC', dn, lvl)]
                        rg = results[(sim_tag, htab, 'gKr', dn, lvl)]
                        vm, vg, vy = pct_val(rm), pct_val(rg), lrow[lee_field]
                        xs_mc.append(vm); xs_gk.append(vg); ys.append(vy)
                        all_mc_l.append(vm); all_gk_l.append(vg); all_y_l.append(vy)
                        by_drug_mc[dn].append(vm); by_drug_gk[dn].append(vg); by_drug_y[dn].append(vy)
                    if len(ys) >= 4:
                        per_lvl[str(lvl)] = dict(
                            n=len(ys),
                            rho_mc=round(float(spearmanr(xs_mc, ys).correlation), 4),
                            rho_gkr=round(float(spearmanr(xs_gk, ys).correlation), 4),
                            boot=paired_boot_rho(xs_mc, xs_gk, ys) if len(ys) >= 10 else None,
                        )
                    else:
                        per_lvl[str(lvl)] = dict(n=len(ys))
                # Per-drug mean across all non-quiescent doses
                common_d = sorted(by_drug_y.keys())
                dm_mc = [float(np.mean(by_drug_mc[dn])) for dn in common_d]
                dm_gk = [float(np.mean(by_drug_gk[dn])) for dn in common_d]
                dm_y = [float(np.mean(by_drug_y[dn])) for dn in common_d]
                # Lee 10 anchored drugs direction
                lee10 = [('quinidine','prolong'),('dofetilide','prolong'),('ibutilide','prolong'),('sotalol','prolong'),
                         ('droperidol','prolong'),('ranolazine','prolong'),('nifedipine','shorten'),
                         ('nitrendipine','shorten'),('diltiazem','shorten'),('verapamil','shorten')]
                mc10 = sum(1 for dn, dr in lee10 if (('prolong' if np.mean(by_drug_mc[dn]) > 0 else 'shorten') == dr))
                gk10 = sum(1 for dn, dr in lee10 if (('prolong' if np.mean(by_drug_gk[dn]) > 0 else 'shorten') == dr))
                ser_res[label] = dict(
                    n_cells=len(all_y_l), n_drugs=len(common_d),
                    rho_pooled_mc=round(float(spearmanr(all_mc_l, all_y_l).correlation), 4),
                    rho_pooled_gkr=round(float(spearmanr(all_gk_l, all_y_l).correlation), 4),
                    per_drug_boot=paired_boot_rho(dm_mc, dm_gk, dm_y),
                    per_level=per_lvl,
                    lee10_mc=f'{mc10}/10', lee10_gkr=f'{gk10}/10',
                )
            tab_l[series_name] = ser_res
        lee_out[htab] = tab_l
    json.dump(lee_out, open(os.path.join(OUT_DIR, 'lee_600s_numeric.json'), 'w'), indent=2)

    # Print crisp executive summary to stdout
    print('\n' + '=' * 75)
    print('DAY 1 STEADY-STATE (600s) EXECUTIVE SUMMARY')
    print('=' * 75)
    print('\n--- PART A: CONVERGENCE (10s -> 600s at 4x Cmax, WO_Milnes MC) ---')
    for r in drifters:
        print(f"  {r['drug']:15s}: APD90 {r['apd90_10s']}->{r['apd90_600s']} ({r['drift_apd90_ms']:+.2f} ms), "
              f"CL {r['cl_10s']}->{r['cl_600s']} ({r['drift_cl_ms']:+.1f} ms), dAPD90c drift {r['drift_apd90c_ms']:+.2f} ms")
    print('  Top-5 600s->1200s residual check:', [(x['drug'], x['diff_600_1200_ms']) for x in check1200])

    print('\n--- PART B: 4-WAY CLASSIFICATION (600s, THRESHOLD-FREE & FITTED) ---')
    for htab in ('WO', 'MAN'):
        print(f'  [{htab}] BLIND-16 c-index (95% CI):')
        for k, v in cls_out[htab]['threshold_free_blind16'].items():
            f0 = cls_out[htab]['fitted_first_opt'][k]
            print(f"    {k:13s}: blind_c={v['c_index']:.4f} {v['c_index_ci']} | all28_c={cls_out[htab]['threshold_free_all28'][k]['c_index']:.4f} "
                  f"| blind_acc={f0['valid']['acc']}/16 (tied range {f0['valid_acc_range']}, {f0['n_tied_train_optima']} ties) | QWK={f0['valid']['qwk']}")
        print(f'  [{htab}] Paired c-index diffs (all28):', {k: (v['obs'], v['p']) for k, v in cls_out[htab]['paired_all28'].items()})
        print(f'  [{htab}] AB2025 metab-adjusted all28 c-index:', {k: v['c_index'] for k, v in cls_out[htab]['threshold_free_ab2025_all28'].items()})

    print('\n--- PART C: BLINOVA TRUE-CONCENTRATION MATCH (600s, Fridericia 1/3) ---')
    for htab in ('WO', 'MAN'):
        r = blin_out[htab]['alpha_0.333']
        print(f"  [{htab}] drug_mean rho: MC={r['rho_drug_mean_mc']:.4f} vs gKr={r['rho_drug_mean_gkr']:.4f} "
              f"(boot p={r['boot_mc_minus_gkr']['p']}, CI={r['boot_mc_minus_gkr']['ci']}) | "
              f"Bnet={r['rho_drug_mean_bnet']:.4f} (p={r['boot_mc_minus_bnet']['p']}) | Margin={r['rho_drug_mean_margin']:.4f} (p={r['boot_mc_minus_margin']['p']})")
        print(f"  [{htab}] per-dose MC={r['per_dose_mc']} vs gKr={r['per_dose_gkr']} | beat_MC={r['rho_beat_mc']} (n={r['n_beat_mc']})")
        print(f"  [{htab}] dir={r['per_drug_dir_mc']} vs {r['per_drug_dir_gkr']} (McNemar p={r['dir_mcnemar']['p']}) | shortening={r['shortening_mc']} ({r['shortening_mc_drugs']}) vs {r['shortening_gkr']}")
        print(f"  [{htab}] verapamil true-conc: blin={r['ccb_detail']['verapamil']['blinova_ms']} vs MC={r['ccb_detail']['verapamil']['mc_ms']} ({r['ccb_detail']['verapamil']['mc_states']})")

    print('\n--- PART D: LEE 2025 NUMERIC TABLES S2-S4 (600s, Fridericia FPDc) ---')
    for htab in ('WO', 'MAN'):
        for ser in ('blinova_doses', 'cmax_ratios'):
            r = lee_out[htab][ser]['fridericia_FPDc']
            b = r['per_drug_boot']
            print(f"  [{htab} {ser:13s}] n_cells={r['n_cells']} drug_mean MC={b['rho_a']} vs gKr={b['rho_b']} (p={b['p']}, CI={b['ci']}) | Lee10 MC={r['lee10_mc']} vs gKr={r['lee10_gkr']}")
    print(f'\nAll Day 1 files written to {OUT_DIR} in {time.time() - t_start:.1f} s')

if __name__ == '__main__':
    main()
