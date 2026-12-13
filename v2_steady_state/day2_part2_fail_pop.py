#!/usr/bin/env python3
"""Day 2 Part 2 (600 s steady state):
  1. Collapse calibration (Fisher exact + EAD rate Spearman), I_Ks null, I_NaL (0.10 & calibrated 0.015)
  2. Population-of-models calibration: N=20 independent + N=20 correlated cells at 600 s steady state
     with exact Clopper-Pearson binomial 95% CIs on reliability bands.
"""
import csv, json, math, os, sys, time, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import spearmanr, fisher_exact, beta as beta_dist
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
CONDS = ['g_Kr', 'g_CaL', 'g_Na', 'g_Ks', 'g_K1', 'g_to', 'g_f', 'g_CaT']
CLS_IDX = {'Low': 0, 'Intermediate': 1, 'High': 2}
CLASSES = ['Low', 'Intermediate', 'High']
N_POP = 20
SIGMA = 0.25
SEED = 20261210

_M = None

def _init_w():
    global _M
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import IPSCModel
    _M = IPSCModel()

def _sim_pop(task):
    from ipsc_cm_ap_model import extract_biomarkers
    key, scales, base_mdp = task
    sc = {c: 1.0 for c in CONDS}
    sc.update(scales)
    _M.scale_conductances(sc)
    t, v = _M.simulate(pre_ms=PRE_SS, run_ms=RUN_MS)
    bm = extract_biomarkers(t, v)
    a90 = float(bm['apd90'])
    mdp = float(bm['mdp'])
    if not math.isnan(a90):
        state = 'beat'
    elif base_mdp is not None and ((float(np.mean(v)) > base_mdp + 20.0) or bool(bm['repol_failure'])):
        state = 'collapse'
    else:
        state = 'quiescent'
    return key, dict(state=state, apd90=a90, mdp=mdp)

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

def c_index(scores, labels):
    s = np.asarray(scores, float); y = np.asarray([CLS_IDX[c] for c in labels])
    pairs = [(i, j) for i in range(len(y)) for j in range(len(y)) if y[i] > y[j]]
    return float(np.mean([1.0 if s[i] > s[j] else (0.5 if s[i] == s[j] else 0.0) for i, j in pairs]))

def clopper_pearson(k, n, alpha=0.05):
    if n == 0: return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]

def main():
    t0 = time.time()
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    nc = {r['drug'].lower(): r for r in csv.DictReader(open(NEWCIPA_CSV))}
    train = [d for d in drugs if d['set'] == 'training']
    valid = [d for d in drugs if d['set'] == 'validation']

    from ipsc_cm_ap_model import IPSCModel, extract_biomarkers
    from ipsc_cm_ap_model_inal import IPSCModelINaL

    m0 = IPSCModel()
    base = m0.biomarkers(pre_ms=PRE_SS, run_ms=RUN_MS)
    ba, bmdp = float(base['apd90']), float(base['mdp'])

    # ===== PART 1: COLLAPSE, IKs, INaL =====
    # Recompute deterministic 600s nominal scores + IKs on 4 workers (fast: ~140 sims = 12s)
    det_tasks = []
    for d in drugs:
        dn = d['drug']; cmax = float(d['cmax_free_nM'])
        ic_k, h_k = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        ic_ks, h_ks = num(nc[dn]['IKsIC50']), num(nc[dn]['IKsh']) or 1.0
        for mult in (1, 2, 3, 4):
            c = mult * cmax
            sc = {'g_Kr': 1 - hill(c, ic_k, h_k), 'g_CaL': 1 - hill(c, ic_c, h_c), 'g_Na': 1 - hill(c, ic_n, h_n)}
            det_tasks.append((('nom', dn, mult), sc, bmdp))
            if ic_ks:
                sc2 = dict(sc); sc2['g_Ks'] = 1 - hill(c, ic_ks, h_ks)
                det_tasks.append((('iks', dn, mult), sc2, bmdp))
    det_res = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_w) as ex:
        for k, v in ex.map(_sim_pop, det_tasks, chunksize=8):
            det_res[k] = v

    def risk_of(r, b_a=ba):
        if r['state'] == 'beat': return (r['apd90'] - b_a) / b_a
        if r['state'] == 'collapse': return ABN_RISK
        return 0.0

    nom_scores = {d['drug']: max(risk_of(det_res[('nom', d['drug'], m)]) for m in (1,2,3,4)) for d in drugs}
    lo, hi = fit_first_cuts([nom_scores[d['drug']] for d in train], [d['tdp_class'] for d in train])
    def call(v): return 'Low' if v <= lo else ('Intermediate' if v <= hi else 'High')

    wb = openpyxl.load_workbook(BLINOVA_XLSX, read_only=True)
    ws = wb['Sheet1']; it = ws.iter_rows(values_only=True); hdr = next(it); di = {n: i for i, n in enumerate(hdr)}
    fix = {'d,l sotalol': 'sotalol', 'd,l,sotalol': 'sotalol'}
    ead_by = collections.defaultdict(list)
    for r in it:
        dn = fix.get(str(r[di['Drug_Name']]).strip().lower(), str(r[di['Drug_Name']]).strip().lower())
        if r[di['EAD']] is not None:
            try: ead_by[dn].append(int(r[di['EAD']]))
            except: pass
    ead_rate = {dn: float(np.mean(v)) for dn, v in ead_by.items()}
    ead_any = {dn: (sum(v) > 0) for dn, v in ead_by.items()}
    coll_14x = {d['drug']: any(det_res[('nom', d['drug'], m)]['state'] == 'collapse' for m in (1,2,3,4)) for d in drugs}
    tp = sum(1 for d in drugs if coll_14x[d['drug']] and ead_any[d['drug']])
    fp = sum(1 for d in drugs if coll_14x[d['drug']] and not ead_any[d['drug']])
    fn = sum(1 for d in drugs if not coll_14x[d['drug']] and ead_any[d['drug']])
    tn = sum(1 for d in drugs if not coll_14x[d['drug']] and not ead_any[d['drug']])
    _, fish_p = fisher_exact([[tp, fp], [fn, tn]])
    rho_ead = spearmanr([nom_scores[d['drug']] for d in drugs], [ead_rate[d['drug']] for d in drugs])

    iks_scores = dict(nom_scores)
    max_iks_diff = 0.0
    for d in drugs:
        dn = d['drug']
        if ('iks', dn, 1) in det_res:
            s_i = max(risk_of(det_res[('iks', dn, m)]) for m in (1,2,3,4))
            max_iks_diff = max(max_iks_diff, abs(s_i - nom_scores[dn]))
            iks_scores[dn] = s_i
    iks_flips = [d['drug'] for d in drugs if call(iks_scores[d['drug']]) != call(nom_scores[d['drug']])]

    # INaL check: original g_NaL=0.10 (scale=1.0) and calibrated g_NaL=0.015 (scale=0.15)
    mi = IPSCModelINaL()
    inal_out = {}
    for scale_base, tag_g in [(1.0, 'gNaL_0.10_orig'), (0.15, 'gNaL_0.015_cal')]:
        mi.scale_conductances({'g_Kr': 1.0, 'g_CaL': 1.0, 'g_Na': 1.0, 'g_NaL': scale_base})
        bi = extract_biomarkers(*mi.simulate(pre_ms=PRE_SS, run_ms=RUN_MS))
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
                mi.scale_conductances({
                    'g_Kr': 1 - hill(c, ic_k, h_k),
                    'g_CaL': 1 - hill(c, ic_c, h_c),
                    'g_Na': 1 - hill(c, ic_n, h_n),
                    'g_NaL': scale_base * (1 - hill(c, ic_nl, h_nl)),
                })
                t, v = mi.simulate(pre_ms=PRE_SS, run_ms=RUN_MS)
                bm = extract_biomarkers(t, v)
                if not math.isnan(bm['apd90']):
                    rks.append((float(bm['apd90']) - bi_a90) / bi_a90)
                elif (float(np.mean(v)) > bi_mdp + 20.0) or bm['repol_failure']:
                    rks.append(ABN_RISK)
                else:
                    rks.append(0.0)
            sc_inal[dn] = max(rks)
        lo_i, hi_i = fit_first_cuts([sc_inal[d['drug']] for d in train], [d['tdp_class'] for d in train])
        pr_i = {dn: ('Low' if v<=lo_i else ('Intermediate' if v<=hi_i else 'High')) for dn, v in sc_inal.items()}
        inal_out[tag_g] = dict(
            base_apd90_ms=round(bi_a90, 2), base_shift_pct=round(100*(bi_a90-ba)/ba, 1),
            c_index_all28=round(c_index([sc_inal[d['drug']] for d in drugs], [d['tdp_class'] for d in drugs]), 4),
            c_index_blind16=round(c_index([sc_inal[d['drug']] for d in valid], [d['tdp_class'] for d in valid]), 4),
            refit_cuts=[round(lo_i, 4), round(hi_i, 4)],
            acc_all28=sum(1 for d in drugs if pr_i[d['drug']]==d['tdp_class']),
            acc_blind16=sum(1 for d in valid if pr_i[d['drug']]==d['tdp_class']),
            ranolazine_pred=pr_i['ranolazine'], mexiletine_pred=pr_i['mexiletine'], verapamil_pred=pr_i['verapamil'],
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
    print('Wrote failure_modes_600s.json:', json.dumps(fm_out, indent=2), flush=True)

    # ===== PART 2: POPULATION CALIBRATION (N=20 independent + N=20 correlated at 600 s) =====
    pop_out = {'n_pop': N_POP, 'sigma': SIGMA, 'cuts': [round(lo, 4), round(hi, 4)]}
    for mode in ('independent', 'correlated'):
        rng = np.random.default_rng(SEED if mode == 'independent' else SEED + 1)
        # Draw healthy beating baseline members
        members = []
        tries = 0
        while len(members) < N_POP and tries < N_POP * 20:
            tries += 1
            if mode == 'correlated':
                f = float(np.exp(rng.normal(0.0, SIGMA)))
                ms = {c: f for c in CONDS}
            else:
                ms = {c: float(np.exp(rng.normal(0.0, SIGMA))) for c in CONDS}
            m0.scale_conductances(ms)
            bm = extract_biomarkers(*m0.simulate(pre_ms=PRE_SS, run_ms=RUN_MS))
            if not math.isnan(bm['apd90']):
                members.append(dict(id=len(members), scales=ms, apd90=float(bm['apd90']), mdp=float(bm['mdp'])))
        print(f'Population {mode}: drew {len(members)} healthy cells in {tries} tries; launching {len(members)*28*4} sims...', flush=True)

        ptasks = []
        for mem in members:
            for d in drugs:
                dn = d['drug']; cmax = float(d['cmax_free_nM'])
                ic_k, h_k = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
                ic_c, h_c = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
                ic_n, h_n = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
                for mult in (1, 2, 3, 4):
                    c = mult * cmax
                    sc = dict(mem['scales'])
                    sc['g_Kr'] *= (1 - hill(c, ic_k, h_k))
                    sc['g_CaL'] *= (1 - hill(c, ic_c, h_c))
                    sc['g_Na'] *= (1 - hill(c, ic_n, h_n))
                    ptasks.append(((mem['id'], dn, mult), sc, mem['mdp']))
        pres = {}
        with ProcessPoolExecutor(max_workers=4, initializer=_init_w) as ex:
            for k, v in ex.map(_sim_pop, ptasks, chunksize=16):
                pres[k] = v

        # Aggregate per drug: argmax class, confidence = fraction agreeing on argmax class, correctness
        per_drug = []
        for d in drugs:
            dn = d['drug']
            calls = []
            risks = []
            for mem in members:
                rk = max(risk_of(pres[(mem['id'], dn, m)], mem['apd90']) for m in (1,2,3,4))
                risks.append(rk); calls.append(call(rk))
            cnt = collections.Counter(calls)
            top_cls, top_n = cnt.most_common(1)[0]
            conf = top_n / len(members)
            correct = int(top_cls == d['tdp_class'])
            per_drug.append(dict(
                drug=dn, true_class=d['tdp_class'], argmax_pred=top_cls,
                conf=round(conf, 4), correct=correct,
                risk_p5=round(float(np.percentile(risks, 5)), 4),
                risk_med=round(float(np.median(risks)), 4),
                risk_p95=round(float(np.percentile(risks, 95)), 4),
                brackets_cut=bool((np.percentile(risks, 5) <= lo <= np.percentile(risks, 95)) or
                                  (np.percentile(risks, 5) <= hi <= np.percentile(risks, 95))),
            ))
        confs = np.array([r['conf'] for r in per_drug])
        corrs = np.array([r['correct'] for r in per_drug])
        pb_r = float(np.corrcoef(confs, corrs)[0, 1]) if np.std(confs) > 0 else 0.0
        # Reliability bands with Clopper-Pearson binomial 95% CIs
        bands = []
        for bname, b_lo, b_hi in [('<0.70', 0.0, 0.70), ('0.70-0.89', 0.70, 0.90), ('>=0.90', 0.90, 1.01)]:
            sub = [r for r in per_drug if b_lo <= r['conf'] < b_hi]
            k = sum(r['correct'] for r in sub); n = len(sub)
            bands.append(dict(
                band=bname, n=n, k_correct=k,
                mean_conf=round(float(np.mean([r['conf'] for r in sub])), 4) if n else None,
                acc=round(k / n, 4) if n else None,
                acc_ci95=clopper_pearson(k, n) if n else None,
            ))
        pop_out[mode] = dict(
            n_healthy_cells=len(members), tries=tries,
            argmax_acc=f'{int(corrs.sum())}/28',
            det_acc=f"{sum(1 for d in drugs if call(nom_scores[d['drug']])==d['tdp_class'])}/28",
            point_biserial_r=round(pb_r, 4),
            n_bracket_cut=sum(1 for r in per_drug if r['brackets_cut']),
            reliability_bands=bands,
            per_drug=per_drug,
        )
        print(f'Population {mode}: argmax={pop_out[mode]["argmax_acc"]}, r={pb_r:.4f}, bands={bands}', flush=True)

    json.dump(pop_out, open(os.path.join(OUT_DIR, 'population_600s.json'), 'w'), indent=2)
    print(f'All Day 2 Part 2 finished in {time.time() - t0:.1f} s')

if __name__ == '__main__':
    main()
