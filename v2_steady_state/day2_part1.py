#!/usr/bin/env python3
"""Day 2 Part 1 (600 s steady state):
  1. 28-drug inverse mechanism recovery (594-hypothesis steady-state grid vs all 28 drugs at 1x & 4x)
  2. Exposure (0.5-2.0x Cmax) and 5-fold inter-lab hERG IC50 (0.2-5.0x) sweeps
  3. Collapse-flag calibration against Blinova EAD rates (at true Blinova concentrations)
  4. I_Ks addition check and I_NaL check (both g_NaL=0.10 and baseline-calibrated g_NaL)
"""
import csv, json, math, os, sys, time, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr, fisher_exact
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
TA1 = os.path.join(CV, '..', 'ta1_causal_prototype')
sys.path.insert(0, TA1)

AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')
NEWCIPA_CSV = os.path.join(CV, 'source_data', 'newCiPA_MV2018.csv')
BLINOVA_XLSX = os.path.join(CV, 'source_data', 'Blinova_etal_2018_data.xlsx')
OUT_DIR = os.path.join(HERE, 'day2_results')
os.makedirs(OUT_DIR, exist_ok=True)

PRE_SS = 600000.0
RUN_MS = 8000.0
ABN_RISK = 2.0
CLS_IDX = {'Low': 0, 'Intermediate': 1, 'High': 2}
CLASSES = ['Low', 'Intermediate', 'High']

_M = None
_BASE = None

def _init_w():
    global _M, _BASE
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import IPSCModel
    _M = IPSCModel()
    _BASE = _M.biomarkers(pre_ms=PRE_SS, run_ms=RUN_MS)

def _sim_one(task):
    from ipsc_cm_ap_model import extract_biomarkers
    key, scales = task
    sc = {'g_Kr': 1.0, 'g_CaL': 1.0, 'g_Na': 1.0, 'g_Ks': 1.0, 'g_K1': 1.0, 'g_to': 1.0}
    sc.update(scales)
    _M.scale_conductances(sc)
    t, v = _M.simulate(pre_ms=PRE_SS, run_ms=RUN_MS)
    bm = extract_biomarkers(t, v)
    a90 = float(bm['apd90'])
    if not math.isnan(a90):
        state = 'beat'
    elif (float(np.mean(v)) > _BASE['mdp'] + 20.0) or bool(bm['repol_failure']):
        state = 'collapse'
    else:
        state = 'quiescent'
    return key, dict(
        state=state,
        apd90=a90, apd50=float(bm['apd50']), mdp=float(bm['mdp']),
        dvdt_max=float(bm['dvdt_max']), rate_bpm=float(bm['rate_bpm']),
        cl=float(bm['cycle_length']),
    )

def hill(c, ic50, h):
    if ic50 is None or ic50 <= 0 or c <= 0:
        return 0.0
    return 1.0 / (1.0 + (ic50 / c) ** h)

def num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None

def fit_first_cuts(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray([CLS_IDX[c] for c in labels])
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

def c_index(scores, labels):
    s = np.asarray(scores, float); y = np.asarray([CLS_IDX[c] for c in labels])
    pairs = [(i, j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    return float(np.mean([1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0) for i, j in pairs]))

def main():
    t0 = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    nc = {r['drug'].lower(): r for r in csv.DictReader(open(NEWCIPA_CSV))}

    from ipsc_cm_ap_model import IPSCModel
    m0 = IPSCModel()
    base = m0.biomarkers(pre_ms=PRE_SS, run_ms=RUN_MS)
    ba = float(base['apd90'])
    bm_keys = ['apd90', 'apd50', 'mdp', 'dvdt_max', 'rate_bpm']
    base_vec = np.array([float(base[k]) for k in bm_keys])

    tasks = []
    # 1. Mechanism recovery grid: 6 channels x 9 singles + 15 pairs x 36 levels = 594 hypotheses
    ch_list = ['g_Kr', 'g_CaL', 'g_Na', 'g_Ks', 'g_K1', 'g_to']
    s_levels = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    p_levels = [0.15, 0.30, 0.50, 0.70, 0.85, 0.95]
    grid_meta = {}
    for ch in ch_list:
        for lv in s_levels:
            k = ('grid_s', ch, lv)
            tasks.append((k, {ch: lv}))
            grid_meta[k] = ({ch}, {ch: lv})
    for i in range(len(ch_list)):
        for j in range(i + 1, len(ch_list)):
            c1, c2 = ch_list[i], ch_list[j]
            for l1 in p_levels:
                for l2 in p_levels:
                    k = ('grid_p', c1, l1, c2, l2)
                    tasks.append((k, {c1: l1, c2: l2}))
                    grid_meta[k] = ({c1, c2}, {c1: l1, c2: l2})

    # 2. Cmax sweep (0.5, 0.75, 1.0, 1.5, 2.0) and hERG IC50 5-fold sweep (0.2, 0.5, 2.0, 5.0)
    cmax_factors = [0.5, 0.75, 1.0, 1.5, 2.0]
    ic50_factors = [0.2, 0.5, 1.0, 2.0, 5.0]
    for d in drugs:
        dn = d['drug']
        cmax = float(d['cmax_free_nM'])
        ic_k, h_k = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for f in cmax_factors:
            for mult in (1, 2, 3, 4):
                c = f * mult * cmax
                sc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
                tasks.append((('cmax_sw', f, dn, mult), sc))
        for f in ic50_factors:
            if f == 1.0:
                continue
            for mult in (1, 2, 3, 4):
                c = mult * cmax
                sc = {'g_Kr': 1 - hill(c, f * ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
                tasks.append((('ic50_sw', f, dn, mult), sc))
        # I_Ks addition (for 7 drugs with IKs IC50 in newCiPA)
        ic_ks, h_ks = num(nc[dn]['IKsIC50']), num(nc[dn]['IKsh']) or 1.0
        if ic_ks:
            for mult in (1, 2, 3, 4):
                c = mult * cmax
                sc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c),
                      'g_Na': 1 - hill(c, ic_n, h_n), 'g_Ks': 1 - hill(c, ic_ks, h_ks)}
                tasks.append((('iks', dn, mult), sc))

    print(f'Launching {len(tasks)} steady-state Day 2 Part 1 simulations across 4 workers...', flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_w) as ex:
        for k, v in ex.map(_sim_one, tasks, chunksize=8):
            res[k] = v
    print(f'Completed {len(tasks)} sims in {time.time() - t0:.1f} s', flush=True)

    # ===== 1. 28-DRUG INVERSE MECHANISM RECOVERY =====
    def norm_rmse(r1, r2):
        if r1['state'] == 'collapse' and r2['state'] == 'collapse':
            return 0.05
        if r1['state'] != 'beat' or r2['state'] != 'beat':
            return 1e6
        v1 = np.array([r1[k] for k in bm_keys])
        v2 = np.array([r2[k] for k in bm_keys])
        return float(np.sqrt(np.mean(((v1 - v2) / np.abs(base_vec)) ** 2)))

    single_keys = [k for k in grid_meta if k[0] == 'grid_s']
    pair_keys = [k for k in grid_meta if k[0] == 'grid_p']
    rec_rows = []
    for d in drugs:
        dn = d['drug']
        cmax = float(d['cmax_free_nM'])
        ic_k, h_k = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for mult in (1, 4):
            c = mult * cmax
            b_k = hill(c, ic_k, h_k); b_c = hill(c, ic_c, h_c); b_n = hill(c, ic_n, h_n)
            true_set = {ch for ch, bf in [('g_Kr', b_k), ('g_CaL', b_c), ('g_Na', b_n)] if bf > 0.05}
            targ = res[('cmax_sw', 1.0, dn, mult)]
            if targ['state'] != 'beat':
                rec_rows.append(dict(drug=dn, mult=mult, state=targ['state'], true=sorted(true_set),
                                     rank1_single=None, single_tag='COLLAPSE', rank1_pair=None, pair_tag='COLLAPSE',
                                     nuisance_iks=False))
                continue
            best_s = min(single_keys, key=lambda k: norm_rmse(targ, res[k]))
            best_p = min(pair_keys, key=lambda k: norm_rmse(targ, res[k]))
            s_set = grid_meta[best_s][0]
            p_set = grid_meta[best_p][0]
            def tag_rec(pred, tr):
                if not tr: return 'NO_SIGNAL'
                if pred == tr: return 'EXACT'
                if tr < pred or pred < tr: return 'PARTIAL'
                return 'MISS'
            rec_rows.append(dict(
                drug=dn, mult=mult, state='beat', true=sorted(true_set),
                rank1_single=sorted(s_set), single_err=round(norm_rmse(targ, res[best_s]), 5),
                single_tag=tag_rec(s_set, true_set),
                rank1_pair=sorted(p_set), pair_err=round(norm_rmse(targ, res[best_p]), 5),
                pair_tag=tag_rec(p_set, true_set),
                nuisance_iks=('g_Ks' in p_set and 'g_Ks' not in true_set),
            ))
    beating_signal = [r for r in rec_rows if r['state'] == 'beat' and len(r['true']) > 0]
    one_ch = [r for r in beating_signal if len(r['true']) == 1]
    two_ch = [r for r in beating_signal if len(r['true']) >= 2]
    rec_summary = dict(
        total_targets=len(rec_rows),
        n_collapse=sum(1 for r in rec_rows if r['state'] != 'beat'),
        n_no_signal=sum(1 for r in rec_rows if r['state'] == 'beat' and len(r['true']) == 0),
        n_beating_with_signal=len(beating_signal),
        single_exact_all=f"{sum(1 for r in beating_signal if r['single_tag']=='EXACT')}/{len(beating_signal)}",
        single_exact_1ch=f"{sum(1 for r in one_ch if r['single_tag']=='EXACT')}/{len(one_ch)}",
        single_exact_2ch=f"{sum(1 for r in two_ch if r['single_tag']=='EXACT')}/{len(two_ch)}",
        pair_exact_all=f"{sum(1 for r in beating_signal if r['pair_tag']=='EXACT')}/{len(beating_signal)}",
        pair_exact_2ch=f"{sum(1 for r in two_ch if r['pair_tag']=='EXACT')}/{len(two_ch)}",
        pair_contains_true=f"{sum(1 for r in beating_signal if set(r['true']) <= set(r['rank1_pair']))}/{len(beating_signal)}",
        pair_nuisance_iks=f"{sum(1 for r in beating_signal if r['nuisance_iks'])}/{len(beating_signal)}",
        detail=rec_rows,
    )
    json.dump(rec_summary, open(os.path.join(OUT_DIR, 'mechanism_recovery_600s.json'), 'w'), indent=2)

    # ===== 2. CMAX AND 5-FOLD IC50 SWEEPS =====
    def risk_of(r):
        if r['state'] == 'beat': return (r['apd90'] - ba) / ba
        if r['state'] == 'collapse': return ABN_RISK
        return 0.0

    train = [d for d in drugs if d['set'] == 'training']
    nom_scores = {d['drug']: max(risk_of(res[('cmax_sw', 1.0, d['drug'], m)]) for m in (1,2,3,4)) for d in drugs}
    lo, hi = fit_first_cuts([nom_scores[d['drug']] for d in train], [d['tdp_class'] for d in train])
    def call(v): return 'Low' if v <= lo else ('Intermediate' if v <= hi else 'High')

    cmax_sw_out = {'cuts': [round(lo, 4), round(hi, 4)], 'by_factor': {}, 'per_drug': {}}
    for f in cmax_factors:
        sc = {d['drug']: max(risk_of(res[('cmax_sw', f, d['drug'], m)]) for m in (1,2,3,4)) for d in drugs}
        preds = {dn: call(v) for dn, v in sc.items()}
        acc = sum(1 for d in drugs if preds[d['drug']] == d['tdp_class'])
        hs = sum(1 for d in drugs if d['tdp_class']=='High' and preds[d['drug']]=='High')
        hfp = sum(1 for d in drugs if d['tdp_class']!='High' and preds[d['drug']]=='High')
        cmax_sw_out['by_factor'][f'{f}x'] = dict(acc=acc, high_sens=f'{hs}/8', high_fp=hfp,
                                                 c_index=round(c_index([sc[d['drug']] for d in drugs], [d['tdp_class'] for d in drugs]), 4))
        for d in drugs:
            cmax_sw_out['per_drug'].setdefault(d['drug'], {})[f'{f}x'] = preds[d['drug']]
    cmax_stable = [dn for dn, mp in cmax_sw_out['per_drug'].items() if len(set(mp.values())) == 1]
    cmax_sw_out['n_stable'] = len(cmax_stable)
    cmax_sw_out['n_flipped'] = 28 - len(cmax_stable)
    cmax_sw_out['flipped_drugs'] = sorted(set(d['drug'] for d in drugs) - set(cmax_stable))

    ic50_sw_out = {'cuts': [round(lo, 4), round(hi, 4)], 'by_factor': {}, 'per_drug': {}}
    for f in ic50_factors:
        if f == 1.0:
            sc = nom_scores
        else:
            sc = {d['drug']: max(risk_of(res[('ic50_sw', f, d['drug'], m)]) for m in (1,2,3,4)) for d in drugs}
        preds = {dn: call(v) for dn, v in sc.items()}
        acc = sum(1 for d in drugs if preds[d['drug']] == d['tdp_class'])
        hs = sum(1 for d in drugs if d['tdp_class']=='High' and preds[d['drug']]=='High')
        hfp = sum(1 for d in drugs if d['tdp_class']!='High' and preds[d['drug']]=='High')
        ic50_sw_out['by_factor'][f'{f}x'] = dict(acc=acc, high_sens=f'{hs}/8', high_fp=hfp,
                                                 c_index=round(c_index([sc[d['drug']] for d in drugs], [d['tdp_class'] for d in drugs]), 4))
        for d in drugs:
            ic50_sw_out['per_drug'].setdefault(d['drug'], {})[f'{f}x'] = preds[d['drug']]
    ic50_stable = [dn for dn, mp in ic50_sw_out['per_drug'].items() if len(set(mp.values())) == 1]
    ic50_sw_out['n_stable'] = len(ic50_stable)
    ic50_sw_out['n_flipped'] = 28 - len(ic50_stable)
    ic50_sw_out['flipped_drugs'] = sorted(set(d['drug'] for d in drugs) - set(ic50_stable))

    json.dump(dict(cmax_sweep=cmax_sw_out, ic50_5fold_sweep=ic50_sw_out),
              open(os.path.join(OUT_DIR, 'uncertainty_sweeps_600s.json'), 'w'), indent=2)

    # ===== 3. COLLAPSE CALIBRATION (against Blinova EAD rates) + IKs =====
    wb = openpyxl.load_workbook(BLINOVA_XLSX, read_only=True)
    ws = wb['Sheet1']; it = ws.iter_rows(values_only=True); hdr = next(it); di = {n: i for i, n in enumerate(hdr)}
    fix = {'d,l sotalol': 'sotalol', 'd,l,sotalol': 'sotalol'}
    ead_by_drug = collections.defaultdict(list)
    for r in it:
        dn = fix.get(str(r[di['Drug_Name']]).strip().lower(), str(r[di['Drug_Name']]).strip().lower())
        if r[di['EAD']] is not None:
            try: ead_by_drug[dn].append(int(r[di['EAD']]))
            except: pass
    ead_rate = {dn: float(np.mean(v)) for dn, v in ead_by_drug.items()}
    ead_any = {dn: (sum(v) > 0) for dn, v in ead_by_drug.items()}
    coll_14x = {d['drug']: any(res[('cmax_sw', 1.0, d['drug'], m)]['state'] == 'collapse' for m in (1,2,3,4)) for d in drugs}
    # 2x2 table
    tp = sum(1 for d in drugs if coll_14x[d['drug']] and ead_any[d['drug']])
    fp = sum(1 for d in drugs if coll_14x[d['drug']] and not ead_any[d['drug']])
    fn = sum(1 for d in drugs if not coll_14x[d['drug']] and ead_any[d['drug']])
    tn = sum(1 for d in drugs if not coll_14x[d['drug']] and not ead_any[d['drug']])
    _, fish_p = fisher_exact([[tp, fp], [fn, tn]])
    sev_vec = [nom_scores[d['drug']] for d in drugs]
    ead_vec = [ead_rate[d['drug']] for d in drugs]
    rho_ead = spearmanr(sev_vec, ead_vec)

    # IKs check
    iks_scores = dict(nom_scores)
    max_iks_diff = 0.0
    for d in drugs:
        dn = d['drug']
        if ('iks', dn, 1) in res:
            s_iks = max(risk_of(res[('iks', dn, m)]) for m in (1,2,3,4))
            max_iks_diff = max(max_iks_diff, abs(s_iks - nom_scores[dn]))
            iks_scores[dn] = s_iks
    iks_preds = {dn: call(v) for dn, v in iks_scores.items()}
    iks_flips = [d['drug'] for d in drugs if iks_preds[d['drug']] != call(nom_scores[d['drug']])]

    # I_NaL check at 600s: both g_NaL=0.10 (original) and calibrated g_NaL=0.015 (preserving baseline APD90 within ~5%)
    from ipsc_cm_ap_model_inal import IPSCModelINaL
    inal_out = {}
    for g_val, tag_g in [(0.10, 'gNaL_0.10_orig'), (0.015, 'gNaL_0.015_calibrated')]:
        mi = IPSCModelINaL({}, g_NaL_base=g_val)
        bi = mi.biomarkers(pre_ms=PRE_SS, run_ms=RUN_MS)
        bi_a90, bi_mdp = float(bi['apd90']), float(bi['mdp'])
        sc_inal = {}
        for d in drugs:
            dn = d['drug']; cmax = float(d['cmax_free_nM'])
            ic_k, h_k = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
            ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
            ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
            ic_nl, h_nl = num(d['inal_ic50_nM']), num(d['inal_h']) or 1.0
            rks = []
            for mult in (1,2,3,4):
                c = mult * cmax
                sc = {'g_Kr': 1-hill(c,ic_k,h_k), 'g_CaL': 1-hill(c,ic_c,h_c),
                      'g_Na': 1-hill(c,ic_n,h_n), 'g_NaL': 1-hill(c,ic_nl,h_nl)}
                mi.scale_conductances(sc)
                t, v = mi.simulate(pre_ms=PRE_SS, run_ms=RUN_MS)
                from ipsc_cm_ap_model import extract_biomarkers
                bm = extract_biomarkers(t, v)
                if not math.isnan(bm['apd90']):
                    rks.append((float(bm['apd90']) - bi_a90) / bi_a90)
                elif (float(np.mean(v)) > bi_mdp + 20.0) or bm['repol_failure']:
                    rks.append(ABN_RISK)
                else:
                    rks.append(0.0)
            sc_inal[dn] = max(rks)
        valid = [d for d in drugs if d['set'] == 'validation']
        lo_i, hi_i = fit_first_cuts([sc_inal[d['drug']] for d in train], [d['tdp_class'] for d in train])
        pr_i = {dn: ('Low' if v<=lo_i else ('Intermediate' if v<=hi_i else 'High')) for dn, v in sc_inal.items()}
        inal_out[tag_g] = dict(
            base_apd90_ms=round(bi_a90, 2), base_shift_pct=round(100*(bi_a90-ba)/ba, 1),
            c_index_all28=round(c_index([sc_inal[d['drug']] for d in drugs], [d['tdp_class'] for d in drugs]), 4),
            c_index_blind16=round(c_index([sc_inal[d['drug']] for d in valid], [d['tdp_class'] for d in valid]), 4),
            refit_cuts=[round(lo_i, 4), round(hi_i, 4)],
            acc_all28=sum(1 for d in drugs if pr_i[d['drug']]==d['tdp_class']),
            acc_blind16=sum(1 for d in valid if pr_i[d['drug']]==d['tdp_class']),
            ranolazine_pred=pr_i['ranolazine'], mexiletine_pred=pr_i['mexiletine'],
            verapamil_pred=pr_i['verapamil'],
        )

    fm_out = dict(
        collapse_calibration=dict(
            table_2x2=[[tp, fp], [fn, tn]], fisher_p=round(float(fish_p), 4),
            n_ead_drugs=tp+fn, n_collapsed=tp+fp,
            collapsed_drugs=sorted(dn for dn, v in coll_14x.items() if v),
            severity_vs_ead_rate_rho=round(float(rho_ead.correlation), 4),
            severity_vs_ead_rate_p=float(rho_ead.pvalue),
        ),
        iks_addition=dict(max_risk_diff=round(max_iks_diff, 6), n_flips=len(iks_flips), flips=iks_flips),
        inal_addition=inal_out,
    )
    json.dump(fm_out, open(os.path.join(OUT_DIR, 'failure_modes_600s.json'), 'w'), indent=2)

    print('\n=== DAY 2 PART 1 SUMMARY ===')
    print('Mechanism recovery (28 drugs x 2 doses = 56 targets):',
          {k: v for k, v in rec_summary.items() if k != 'detail'})
    print('Cmax sweep (0.5-2.0x): stable', cmax_sw_out['n_stable'], '/ 28, flipped:', cmax_sw_out['n_flipped'])
    print('IC50 5-fold sweep (0.2-5.0x): stable', ic50_sw_out['n_stable'], '/ 28, flipped:', ic50_sw_out['n_flipped'])
    print('Collapse calibration:', fm_out['collapse_calibration'])
    print('IKs addition:', fm_out['iks_addition'])
    print('INaL addition:', json.dumps(fm_out['inal_addition'], indent=2))
    print(f'Total wall time: {time.time() - t0:.1f} s')

if __name__ == '__main__':
    main()
