#!/usr/bin/env python3
"""Generate 4 publication-grade figures (PDF + 300-DPI PNG) for JPM-D-26-00335 Rev 1."""
import csv, json, math, os, sys, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
TA1 = os.path.join(CV, '..', 'ta1_causal_prototype')
sys.path.insert(0, TA1)

FIG_DIR = os.path.join(HERE, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')
BLINOVA_XLSX = os.path.join(CV, 'source_data', 'Blinova_etal_2018_data.xlsx')
PACI_CELLML = os.path.join(HERE, 'paci_2013_ventricular.cellml')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = '#0072B2'
C_ORG = '#E69F00'
C_VERM = '#D55E00'
C_TEAL = '#009E73'
C_PURP = '#CC79A7'
C_SKY = '#56B4E9'
C_GREY = '#555555'
C_DARK = '#222222'

def hill(c, ic50, h):
    if ic50 is None or ic50 <= 0 or c <= 0: return 0.0
    return 1.0 / (1.0 + (ic50 / c) ** h)

def num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None

_KM = None
def _init_k():
    global _KM
    sys.path.insert(0, TA1)
    from ipsc_cm_ap_model import IPSCModel
    _KM = IPSCModel()

def _sim_k(task):
    from ipsc_cm_ap_model import extract_biomarkers
    key, sc, bmdp = task
    s = {'g_Kr': 1.0, 'g_CaL': 1.0, 'g_Na': 1.0, 'g_Ks': 1.0, 'g_K1': 1.0, 'g_to': 1.0, 'g_f': 1.0, 'g_CaT': 1.0}
    s.update(sc)
    _KM.scale_conductances(s)
    t, v = _KM.simulate(pre_ms=600000.0, run_ms=8000.0)
    bm = extract_biomarkers(t, v)
    a90, cl = float(bm['apd90']), float(bm['cycle_length'])
    if not math.isnan(a90): state = 'beat'
    elif (float(np.mean(v)) > bmdp + 20.0) or bool(bm['repol_failure']): state = 'collapse'
    else: state = 'quiescent'
    return key, dict(state=state, apd90=a90, cl=cl)

def compute_fig3_cache():
    cache_p = os.path.join(HERE, 'day2_results', 'fig3_blinova_cache.json')
    if os.path.exists(cache_p):
        return json.load(open(cache_p))
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    # Blinova measured means
    wb = openpyxl.load_workbook(BLINOVA_XLSX, read_only=True)
    ws = wb['Sheet1']; it = ws.iter_rows(values_only=True); hdr = next(it); di = {n: i for i, n in enumerate(hdr)}
    fix = {'d,l sotalol': 'sotalol', 'd,l,sotalol': 'sotalol'}
    by_dc = collections.defaultdict(list)
    for r in it:
        dn = fix.get(str(r[di['Drug_Name']]).strip().lower(), str(r[di['Drug_Name']]).strip().lower())
        c = r[di['conc']]; v = r[di['ddFPDc']]
        if c in (1, 2, 3, 4) and v is not None:
            try:
                fv = float(v)
                if not math.isnan(fv): by_dc[(dn, int(c))].append(fv)
            except: pass
    bl = {k: float(np.median(vs)) for k, vs in by_dc.items()}

    # Kernik 600s WO Blinova matched (112 sims = ~10 s on 4 workers)
    from ipsc_cm_ap_model import IPSCModel, extract_biomarkers
    m0 = IPSCModel()
    base = m0.biomarkers(pre_ms=600000.0, run_ms=8000.0)
    ba, bcl, bmdp = float(base['apd90']), float(base['cycle_length']), float(base['mdp'])
    bapdc = ba / ((bcl / 1000.0) ** (1.0 / 3.0))
    tasks = []
    for d in drugs:
        dn = d['drug']
        ik, hk = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        for ci in (1, 2, 3, 4):
            c = num(d[f'blinova_c{ci}_nM'])
            sc = {'g_Kr': 1 - hill(c, ik, hk), 'g_CaL': 1 - hill(c, ic, hc), 'g_Na': 1 - hill(c, in_, hn)}
            tasks.append(((dn, ci), sc, bmdp))
    kres = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_k) as ex:
        for k, v in ex.map(_sim_k, tasks, chunksize=8):
            kres[k] = v

    per_drug = []
    for d in drugs:
        dn = d['drug']
        obs_l, pred_l, states = [], [], []
        for ci in (1, 2, 3, 4):
            r = kres[(dn, ci)]
            states.append(r['state'])
            obs_l.append(bl[(dn, ci)])
            if r['state'] == 'beat' and not math.isnan(r['cl']) and r['cl'] > 0:
                pred_l.append(r['apd90'] / ((r['cl'] / 1000.0) ** (1.0 / 3.0)) - bapdc)
            elif r['state'] == 'collapse':
                pred_l.append(None)
            else:
                pred_l.append(0.0)
        any_coll = any(s == 'collapse' for s in states)
        beat_preds = [x for x in pred_l if x is not None]
        per_drug.append(dict(
            drug=dn, tdp_class=d['tdp_class'],
            obs_mean=round(float(np.mean(obs_l)), 2),
            pred_mean_beat=round(float(np.mean(beat_preds)), 2) if beat_preds else None,
            any_collapse=any_coll, n_collapse=sum(s == 'collapse' for s in states),
        ))

    # Paci-2013 4 CCBs at Blinova concentrations (16 sims = ~3 s)
    import myokit
    mp = myokit.formats.importer('cellml').model(PACI_CELLML)
    pbase = {k: float(mp.get(q).eval()) for k, q in [('g_Kr', 'i_Kr.g_Kr'), ('g_CaL', 'i_CaL.g_CaL'), ('g_Na', 'i_Na.g_Na')]}
    simp = myokit.Simulation(mp)
    simp.set_constant('stim_mode.stim_flag', 0.0)
    pinit = list(simp.default_state())
    simp.pre(600.0)
    dp0 = simp.run(12.0, log=['environment.time', 'Membrane.Vm'], log_interval=0.0005)
    bm0 = extract_biomarkers(np.asarray(dp0['environment.time']) * 1000.0, np.asarray(dp0['Membrane.Vm']) * 1000.0)
    p_apdc0 = float(bm0['apd90']) / ((float(bm0['cycle_length']) / 1000.0) ** (1.0 / 3.0))
    paci_ccb = {}
    for dn in ('verapamil', 'diltiazem', 'nifedipine', 'nitrendipine'):
        d = next(x for x in drugs if x['drug'] == dn)
        ik, hk = float(d['herg_wo_ic50_nM']), float(d['herg_wo_h'])
        ic, hc = num(d['ical_ic50_nM']), num(d['ical_h']) or 1.0
        in_, hn = num(d['ina_ic50_nM']), num(d['ina_h']) or 1.0
        vals = []
        for ci in (1, 2, 3, 4):
            c = num(d[f'blinova_c{ci}_nM'])
            simp.set_default_state(pinit); simp.reset(); simp.set_constant('stim_mode.stim_flag', 0.0)
            simp.set_constant('i_Kr.g_Kr', pbase['g_Kr'] * (1 - hill(c, ik, hk)))
            simp.set_constant('i_CaL.g_CaL', pbase['g_CaL'] * (1 - hill(c, ic, hc)))
            simp.set_constant('i_Na.g_Na', pbase['g_Na'] * (1 - hill(c, in_, hn)))
            simp.pre(600.0)
            dp = simp.run(12.0, log=['environment.time', 'Membrane.Vm'], log_interval=0.0005)
            bm = extract_biomarkers(np.asarray(dp['environment.time']) * 1000.0, np.asarray(dp['Membrane.Vm']) * 1000.0)
            apdc = float(bm['apd90']) / ((float(bm['cycle_length']) / 1000.0) ** (1.0 / 3.0))
            vals.append(round(apdc - p_apdc0, 1))
        paci_ccb[dn] = vals

    out = dict(per_drug=per_drug, paci_ccb=paci_ccb)
    json.dump(out, open(cache_p, 'w'), indent=2)
    return out

def make_fig1():
    rows = list(csv.DictReader(open(os.path.join(HERE, 'day1_results', 'convergence_audit.csv'))))
    csum = json.load(open(os.path.join(HERE, 'day1_results', 'convergence_summary.json')))
    beat = [r for r in rows if r['state_600s'] == 'beat']
    beat.sort(key=lambda r: float(r['drift_apd90c_ms']))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={'width_ratios': [1.25, 1.0]})
    names = [r['drug'].capitalize() for r in beat]
    drifts = [float(r['drift_apd90c_ms']) for r in beat]
    colors = [C_VERM if d > 25 else (C_BLUE if d > 5 else C_GREY) for d in drifts]
    y = np.arange(len(names))
    ax1.barh(y, drifts, color=colors, height=0.72, alpha=0.9)
    ax1.axvline(5.0, color=C_DARK, ls='--', lw=1.0, label='5 ms drift threshold (22/23 beaters)')
    ax1.set_yticks(y); ax1.set_yticklabels(names, fontsize=7.5)
    ax1.set_xlabel(r'Fridericia $\Delta\mathrm{APD}_{90c}$ drift: 10 s $\rightarrow$ 600 s (ms)')
    ax1.set_title('A. Limit-cycle drift at 4× free $C_{\\max}$ (23 beating drugs)')
    ax1.legend(loc='lower right', frameon=False)
    ax1.set_xlim(0, 82)
    for i, v in enumerate(drifts):
        if v > 25:
            ax1.text(v + 1.2, i, f'+{v:.1f}', va='center', fontsize=7.2, color=C_VERM, fontweight='bold')

    # Panel B: Trajectories for top 5 drifting drugs (10s, 60s, 180s, 600s, 1200s)
    top5 = csum['top5_1200s_check']
    t_pts = [10, 60, 180, 600, 1200]
    pal = [C_VERM, C_BLUE, C_TEAL, C_ORG, C_PURP]
    row_map = {r['drug']: r for r in beat}
    for idx, rec in enumerate(top5):
        dn = rec['drug']; r = row_map[dn]
        ys = [float(r['apd90_10s']), float(r['apd90_60s']), float(r['apd90_180s']), float(r['apd90_600s']), float(rec['apd90_1200s'])]
        # Plot relative to 10s so all 5 curves fit cleanly on one axis
        dy = [v - ys[0] for v in ys]
        ax2.plot(t_pts, dy, '-o', color=pal[idx], lw=1.8, ms=4.8, label=f"{dn.capitalize()} (+{dy[3]:.1f} ms)")
    ax2.set_xscale('log')
    ax2.set_xticks(t_pts); ax2.set_xticklabels(['10 s', '60 s', '180 s', '600 s', '1200 s'])
    ax2.axvline(600, color=C_GREY, ls=':', lw=1.1)
    ax2.text(630, 3, '600 s\n(≤1.1 ms\nresidual)', fontsize=7.2, color=C_GREY)
    ax2.set_xlabel('Pre-pacing duration (log scale)')
    ax2.set_ylabel(r'Change in raw $\mathrm{APD}_{90}$ from 10 s (ms)')
    ax2.set_title('B. Convergence trajectories (top 5 drifters)')
    ax2.legend(loc='upper left', frameon=False)
    ax2.set_ylim(-2, 50)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig1_convergence.{ext}'))
    plt.close(fig)

def make_fig2():
    cls = json.load(open(os.path.join(HERE, 'day1_results', 'classification_600s.json')))
    av1 = json.load(open(os.path.join(HERE, 'day2_results', 'avenue1_qnet_600s.json')))
    av2 = json.load(open(os.path.join(HERE, 'day2_results', 'avenue2_paci2013_600s.json')))
    av3 = json.load(open(os.path.join(HERE, 'day2_results', 'avenue3_paced_600s.json')))
    av4 = json.load(open(os.path.join(HERE, 'day2_results', 'avenue4_mc_noise.json')))
    p20 = json.load(open(os.path.join(HERE, 'day2_results', 'paci2020_600s.json')))
    r2 = json.load(open(os.path.join(HERE, 'day2_results', 'round2_resolution.json')))
    p20_q1 = r2['paci20_paced_and_qnet']['1.0Hz']['WO']['qnet_min_override']

    wo_bl = cls['WO']['threshold_free_blind16']
    wo_all = cls['WO']['threshold_free_all28']

    models = [
        ('$B_{\\mathrm{net}}$ (4-ch)', wo_bl['Bnet_4ch']['c_index'], wo_bl['Bnet_4ch']['c_index_ci'], wo_all['Bnet_4ch']['c_index'], wo_all['Bnet_4ch']['c_index_ci'], C_TEAL),
        ('$B_{\\mathrm{net}}$ (3-ch)', wo_bl['Bnet_3ch']['c_index'], wo_bl['Bnet_3ch']['c_index_ci'], wo_all['Bnet_3ch']['c_index'], wo_all['Bnet_3ch']['c_index_ci'], C_TEAL),
        ('Paci-2020 $q_{\\mathrm{Net}}$ (1.0 Hz)', p20_q1['c_blind16'], p20_q1['ci_blind16'], p20_q1['c_all28'], p20_q1['ci_all28'], C_PURP),
        ('Paci-2013 MC', av2['tables']['wo']['mc']['c_blind16'], av2['tables']['wo']['mc']['ci_blind16'], av2['tables']['wo']['mc']['c_all28'], av2['tables']['wo']['mc']['ci_all28'], C_BLUE),
        ('Paci-2020 MC (4-ch, spont.)', p20['tables']['WO']['mc4']['c_blind16'], p20['tables']['WO']['mc4']['ci_blind16'], p20['tables']['WO']['mc4']['c_all28'], p20['tables']['WO']['mc4']['ci_all28'], C_PURP),
        ('Kernik-2019 MC', wo_bl['Kernik_MC']['c_index'], wo_bl['Kernik_MC']['c_index_ci'], wo_all['Kernik_MC']['c_index'], wo_all['Kernik_MC']['c_index_ci'], C_BLUE),
        ('Kernik-2019 Paced (1.25 Hz)', av3['tables']['wo']['mc']['c_blind16'], av3['tables']['wo']['mc']['ci_blind16'], av3['tables']['wo']['mc']['c_all28'], av3['tables']['wo']['mc']['ci_all28'], C_SKY),
        ('Kernik-2019 $g_{\\mathrm{Kr}}$', wo_bl['Kernik_gKr']['c_index'], wo_bl['Kernik_gKr']['c_index_ci'], wo_all['Kernik_gKr']['c_index'], wo_all['Kernik_gKr']['c_index_ci'], C_ORG),
        ('Plain hERG Margin', wo_bl['Plain_Margin']['c_index'], wo_bl['Plain_Margin']['c_index_ci'], wo_all['Plain_Margin']['c_index'], wo_all['Plain_Margin']['c_index_ci'], C_ORG),
        ('Kernik-2019 $q_{\\mathrm{Net}}$ (spont.)', av1['tables']['wo']['spont_qnet_coll_override']['c_blind16'], av1['tables']['wo']['spont_qnet_coll_override']['ci_blind16'], av1['tables']['wo']['spont_qnet_coll_override']['c_all28'], av1['tables']['wo']['spont_qnet_coll_override']['ci_all28'], C_VERM),
        ('Paci-2020 $q_{\\mathrm{Net}}$ (spont.)', p20['tables']['WO']['qnet_mc4']['c_blind16'], p20['tables']['WO']['qnet_mc4']['ci_blind16'], p20['tables']['WO']['qnet_mc4']['c_all28'], p20['tables']['WO']['qnet_mc4']['ci_all28'], C_VERM),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.0), gridspec_kw={'width_ratios': [1.3, 1.05]})
    y = np.arange(len(models))[::-1]
    for i, (lbl, cbl, cibl, call, ciall, col) in enumerate(models):
        yi = y[i]
        ax1.errorbar(cbl, yi + 0.16, xerr=[[cbl - cibl[0]], [cibl[1] - cbl]], fmt='o', color=col, ms=5.6, capsize=2.8, lw=1.5)
        ax1.errorbar(call, yi - 0.16, xerr=[[call - ciall[0]], [ciall[1] - call]], fmt='s', mfc='white', mec=col, ecolor=col, ms=5.0, capsize=2.3, lw=1.15, alpha=0.85)
        ax1.text(1.02, yi + 0.16, f'{cbl:.2f}', va='center', fontsize=7.3, color=col, fontweight='bold')
        ax1.text(1.02, yi - 0.16, f'{call:.2f}', va='center', fontsize=7.0, color=C_GREY)
    ax1.axvline(0.5, color=C_GREY, ls=':', lw=0.9)
    ax1.set_yticks(y); ax1.set_yticklabels([m[0] for m in models], fontsize=8.0)
    ax1.set_xlim(0.0, 1.12); ax1.set_ylim(-0.6, len(models) - 0.4)
    ax1.set_xlabel('Threshold-free ordinal concordance index (c-index, 95% bootstrap CI)')
    ax1.set_title('A. Classification discrimination (White Oak hERG, 600 s)')
    h1 = ax1.errorbar([], [], xerr=0.05, fmt='o', color=C_DARK, ms=5.5, capsize=3, label='Blind-16 (n=16)')
    h2 = ax1.errorbar([], [], xerr=0.05, fmt='s', mfc='white', mec=C_DARK, ecolor=C_DARK, ms=5.0, capsize=2.5, label='All-28 (n=28)')
    ax1.legend(handles=[h1, h2], loc='upper left', frameon=True, facecolor='white', framealpha=0.92)

    # Panel B: Monte Carlo 5-fold assay noise propagation (N=500 algebraic; N=40 paired ODE panels with jittered draws)
    mkeys = [('bnet4', '$B_{\\mathrm{net}}$\n(4-ch)', C_TEAL), ('bnet3', '$B_{\\mathrm{net}}$\n(3-ch)', C_TEAL),
             ('paci20_mc4', 'Paci-2020\n(4-ch)', C_PURP), ('kernik_mc', 'Kernik-2019\nMC', C_BLUE),
             ('margin', 'Plain\nMargin', C_ORG)]
    xpos = np.arange(len(mkeys))
    rng_jit = np.random.default_rng(7)
    for r_idx, (reg, rlbl, dx, alpha) in enumerate([
        ('fivefold_95span', '5-fold 95% span ($\\sigma_{\\log10}=0.18$)', -0.17, 0.95),
        ('fivefold_2sd', '0.2–5× 95% span ($\\sigma_{\\log10}=0.36$)', +0.17, 0.48),
    ]):
        for j, (mk, ml, col) in enumerate(mkeys):
            s = av4[reg][mk]['all28']
            ax2.plot([xpos[j] + dx, xpos[j] + dx], [s['p05'], s['p95']], color=col, lw=1.2, alpha=alpha)
            ax2.bar(xpos[j] + dx, s['q75'] - s['q25'], bottom=s['q25'], width=0.25, color=col, alpha=alpha * 0.65, edgecolor=col, lw=1.1)
            if 'draws' in s:
                jit = rng_jit.uniform(-0.08, 0.08, len(s['draws']))
                ax2.scatter(xpos[j] + dx + jit, s['draws'], s=8, color=col, alpha=0.38, edgecolors='none', zorder=4)
            ax2.plot(xpos[j] + dx, s['median'], 'o', color='white', mec=C_DARK, ms=4.5, zorder=6)
    ax2.set_xticks(xpos); ax2.set_xticklabels([m[1] for m in mkeys], fontsize=7.6)
    ax2.set_ylim(0.64, 0.96)
    ax2.set_ylabel('All-28 ordinal c-index under noisy $\\mathrm{IC}_{50}$s')
    ax2.set_title('B. Inter-lab $\\mathrm{IC}_{50}$ noise (N=500 alg; N=40 ODE)')
    from matplotlib.patches import Patch
    p1 = Patch(facecolor=C_GREY, alpha=0.85, edgecolor=C_DARK, label='5-fold 95% span ($\\sigma_{\\log10}=0.18$)')
    p2 = Patch(facecolor=C_GREY, alpha=0.35, edgecolor=C_DARK, label='0.2–5× 95% span ($\\sigma_{\\log10}=0.36$)')
    ax2.legend(handles=[p1, p2], loc='lower left', frameon=True, facecolor='white', framealpha=0.92, fontsize=7.2)

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig2_classification.{ext}'))
    plt.close(fig)

def make_fig3():
    cache = compute_fig3_cache()
    bl = json.load(open(os.path.join(HERE, 'day1_results', 'blinova_600s_matched.json')))
    ccb = bl['WO']['alpha_0.333']['ccb_detail']

    fig = plt.figure(figsize=(11.8, 4.9))
    ax1 = fig.add_axes([0.07, 0.13, 0.40, 0.77])

    # Panel A: Blinova drug-mean ddFPDc vs Kernik-2019 MC dAPD90c with OFF-AXIS collapse strip
    # Neutral colors (beating vs any-dose collapse) -- NO misleading CiPA class coloring!
    beaters = [r for r in cache['per_drug'] if not r['any_collapse']]
    collapsers = [r for r in cache['per_drug'] if r['any_collapse']]

    ax1.axhline(0, color='#bbbbbb', lw=0.8, ls='--')
    ax1.axvline(0, color='#bbbbbb', lw=0.8, ls='--')
    ax1.scatter([r['obs_mean'] for r in beaters], [r['pred_mean_beat'] for r in beaters],
                s=44, color=C_BLUE, edgecolors='white', lw=0.6, zorder=4, label=f'Beating at all 4 doses (n={len(beaters)})')

    # Off-axis collapse strip at y = 245 ms (clearly separated by dashed horizontal line)
    y_strip = 245.0
    ax1.axhline(215.0, color=C_GREY, lw=0.9, ls=':')
    ax1.axhspan(215.0, 290.0, color='#f6ebe8', alpha=0.65, zorder=1)
    ax1.text(-168, 272, f'Off-axis: repolarization collapse at ≥1 dose (n={len(collapsers)})', fontsize=7.3, color=C_VERM, fontweight='bold')
    for idx, r in enumerate(collapsers):
        yj = y_strip + ((idx % 3) - 1) * 7.0
        ax1.scatter(r['obs_mean'], yj, s=46, marker='^', color=C_VERM, edgecolors='white', lw=0.5, zorder=5,
                    label=f'Repolarization collapse at ≥1 dose (n={len(collapsers)})' if idx == 0 else None)

    # Clean non-overlapping annotations for key physiological landmarks
    ann = {
        'verapamil': (-12, -28),
        'diltiazem': (-4, 22),
        'nifedipine': (16, 4),
        'nitrendipine': (-16, -24),
        'sotalol': (12, -4),
    }
    for r in cache['per_drug']:
        if r['drug'] in ann:
            dx, dy = ann[r['drug']]
            yv = y_strip if r['any_collapse'] else r['pred_mean_beat']
            ax1.annotate(r['drug'].capitalize(), (r['obs_mean'], yv), xytext=(dx, dy),
                         textcoords='offset points', fontsize=7.6, color=C_VERM if r['any_collapse'] else C_DARK,
                         fontweight='bold' if r['drug'] == 'verapamil' else 'normal',
                         arrowprops=dict(arrowstyle='-', color='#888888', lw=0.7))

    ax1.set_xlim(-175, 225); ax1.set_ylim(-100, 295)
    ax1.set_xlabel(r'Measured Blinova drug-mean $\Delta\Delta\mathrm{FPD}_c$ (ms)')
    ax1.set_ylabel(r'Kernik-2019 MC drug-mean $\Delta\mathrm{APD}_{90c}$ (ms)')
    ax1.set_title(r'A. Blinova (2018) true concentrations (drug-mean $\rho=0.66$)', pad=8)
    ax1.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.94, fontsize=7.3)

    gs_r = fig.add_gridspec(2, 2, left=0.55, right=0.98, top=0.89, bottom=0.13, hspace=0.44, wspace=0.28)
    sub_drugs = ['verapamil', 'diltiazem', 'nifedipine', 'nitrendipine']
    for idx, dn in enumerate(sub_drugs):
        ax = fig.add_subplot(gs_r[idx // 2, idx % 2])
        rec = ccb[dn]
        xs = np.array([1, 2, 3, 4])
        obs = np.array(rec['blinova_ms'])
        kmc = np.array([np.nan if s == 'collapse' else v for v, s in zip(rec['mc_ms'], rec['mc_states'])])
        kgk = np.array([np.nan if v > 500 else v for v in rec['gkr_ms']])
        pmc = np.array(cache['paci_ccb'][dn])

        ax.axhline(0, color='#cccccc', lw=0.7, ls='--')
        ax.plot(xs, obs, '-o', color=C_DARK, lw=1.8, ms=4.5, label='Blinova measured')
        ax.plot(xs, kmc, '-s', color=C_BLUE, lw=1.6, ms=4.2, label='Kernik-2019 MC')
        ax.plot(xs, pmc, '-D', color=C_TEAL, lw=1.6, ms=4.2, label='Paci-2013 MC')
        ax.plot(xs, kgk, ':^', color=C_ORG, lw=1.3, ms=4.0, label='Kernik $g_{\\mathrm{Kr}}$-only')
        # Mark verapamil c4 collapse off-axis at top
        if dn == 'verapamil':
            ax.scatter([4], [115], marker='^', s=52, color=C_VERM, zorder=6)
            ax.annotate('collapse', (4, 115), xytext=(-36, -3), textcoords='offset points', fontsize=6.8, color=C_VERM, fontweight='bold')
        ax.set_title(dn.capitalize(), fontsize=8.8, fontweight='bold', pad=3)
        ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(['$c_1$', '$c_2$', '$c_3$', '$c_4$'], fontsize=7.5)
        ax.set_ylim(-295, 135)
        if idx % 2 == 0:
            ax.set_ylabel(r'$\Delta\mathrm{APD}_{90c}$ / $\Delta\Delta\mathrm{FPD}_c$ (ms)', fontsize=7.6)
        if idx == 0:
            ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.9, fontsize=6.4, handlelength=1.6)
    fig.text(0.765, 0.945, 'B. Calcium-channel blocker dose responses (Blinova doses)', ha='center', fontsize=10, fontweight='bold')

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig3_continuous_blinova_lee.{ext}'))
    plt.close(fig)

def make_fig4():
    pop = json.load(open(os.path.join(HERE, 'day2_results', 'population_600s.json')))
    unc = json.load(open(os.path.join(HERE, 'day2_results', 'uncertainty_sweeps_600s.json')))
    mec = json.load(open(os.path.join(HERE, 'day2_results', 'mechanism_recovery_600s.json')))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.6, 3.8))

    # Panel A: Population reliability diagram with Clopper-Pearson binomial 95% CIs
    ax1.plot([0.35, 1.02], [0.35, 1.02], '--', color=C_GREY, lw=1.0, label='Ideal calibration')
    for mode, lbl, col, mk, dx in [
        ('independent', 'Independent (N=20)', C_BLUE, 'o', -0.012),
        ('correlated', 'Correlated (N=20)', C_VERM, 's', +0.012),
    ]:
        xs, ys, lo, hi, ns = [], [], [], [], []
        for b in pop[mode]['reliability_bands']:
            xs.append(b['mean_conf'] + dx)
            ys.append(b['acc'])
            lo.append(b['acc'] - b['acc_ci95'][0])
            hi.append(b['acc_ci95'][1] - b['acc'])
            ns.append(b['n'])
        ax1.errorbar(xs, ys, yerr=[lo, hi], fmt=mk + '-', color=col, ms=5.5, capsize=3, lw=1.4, label=lbl)
        # Annotate top band n=18
        ax1.annotate(f'n={ns[-1]}', (xs[-1], ys[-1]), xytext=(-24, -14 if mode=='correlated' else 8),
                     textcoords='offset points', fontsize=7.2, color=col)
    ax1.set_xlim(0.45, 1.03); ax1.set_ylim(-0.02, 1.05)
    ax1.set_xlabel('Mean population agreement (confidence)')
    ax1.set_ylabel('Observed accuracy (95% Clopper-Pearson CI)')
    ax1.set_title('A. Population reliability (600 s)')
    ax1.legend(loc='upper left', frameon=False, fontsize=7.2)

    # Panel B: 5-fold hERG IC50 sweep & Cmax sweep (High false positives & c-index)
    ic_f = ['0.2x', '0.5x', '1.0x', '2.0x', '5.0x']
    ic_x = [0.2, 0.5, 1.0, 2.0, 5.0]
    ic_fp = [unc['ic50_5fold_sweep']['by_factor'][k]['high_fp'] for k in ic_f]
    ic_c = [unc['ic50_5fold_sweep']['by_factor'][k]['c_index'] for k in ic_f]
    cm_f = ['0.5x', '0.75x', '1.0x', '1.5x', '2.0x']
    cm_x = [0.5, 0.75, 1.0, 1.5, 2.0]
    cm_fp = [unc['cmax_sweep']['by_factor'][k]['high_fp'] for k in cm_f]

    ax2.plot(ic_x, ic_fp, '-o', color=C_VERM, lw=1.8, ms=5.5, label='hERG $\\mathrm{IC}_{50}$ sweep (High FP)')
    ax2.plot(cm_x, cm_fp, '--s', color=C_BLUE, lw=1.6, ms=5.0, label='Free $C_{\\max}$ sweep (High FP)')
    ax2.set_xscale('log')
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0]); ax2.set_xticklabels(['0.2×', '0.5×', '1×', '2×', '5×'])
    ax2.axvline(1.0, color=C_GREY, ls=':', lw=0.9)
    ax2.set_xlabel('Input multiplier (log scale)')
    ax2.set_ylabel('High-risk false positives (out of 20 non-High)')
    ax2.set_title('B. Exposure & 5-fold $\\mathrm{IC}_{50}$ sweeps')
    ax2.set_ylim(-0.6, 13.5)
    ax2.legend(loc='upper right', frameon=False, fontsize=7.2)

    # Panel C: 28-drug (46 beating targets) inverse mechanism recovery
    cats = ['1-ch target\n(single grid,\nn=27)', '2-ch target\n(single grid,\nn=19)', '2-ch target\n(pair grid,\nn=19)', 'Pair contains\ntrue block\n(n=46)', 'Nuisance $g_{\\mathrm{Ks}}$\nappended\n(n=46)']
    vals = [24/27*100, 0/19*100, 14/19*100, 41/46*100, 20/46*100]
    lbls = ['24/27', '0/19', '14/19', '41/46', '20/46']
    cols = [C_TEAL, C_VERM, C_BLUE, C_SKY, C_ORG]
    xp = np.arange(len(cats))
    ax3.bar(xp, vals, color=cols, width=0.62, alpha=0.9)
    for xi, v, lb in zip(xp, vals, lbls):
        ax3.text(xi, v + 2.5, lb, ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=C_DARK)
    ax3.set_xticks(xp); ax3.set_xticklabels(cats, fontsize=6.8)
    ax3.set_ylim(0, 108)
    ax3.set_ylabel('Share of beating targets (%)')
    ax3.set_title('C. Inverse mechanism recovery (56 targets)')

    plt.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'fig4_failure_modes.{ext}'))
    plt.close(fig)

if __name__ == '__main__':
    make_fig1(); print('Made fig1_convergence')
    make_fig2(); print('Made fig2_classification')
    make_fig3(); print('Made fig3_continuous_blinova_lee')
    make_fig4(); print('Made fig4_failure_modes')
    print('All 4 figures saved in', FIG_DIR)
