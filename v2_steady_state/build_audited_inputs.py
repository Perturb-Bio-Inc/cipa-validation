#!/usr/bin/env python3
"""Build audited 28-drug input table from primary FDA/CiPA datasets + Blinova Table S2.
"""
import csv, os, collections
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
CV = os.path.dirname(HERE)
FDA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'primary_fda_cipa')
NEWCIPA = os.path.join(CV, 'source_data', 'newCiPA_MV2018.csv')
REF = os.path.join(CV, 'cipa_28drug_reference.csv')
OUT_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')

# Verbatim from Blinova et al. (2018) Cell Reports 24:3582-3592, PMC6226030 Supplemental Table 2
# Format: drug -> (cmax_uM, c1_uM, c2_uM, c3_uM, c4_uM)
BLINOVA_TABLE_S2_UM = {
    'azimilide':      (0.07,     0.01,    0.10,    1.00,    10.00),
    'bepridil':       (0.032,    0.01,    0.10,    1.00,    10.00),
    'sotalol':        (15.0,     0.1,     1.0,     10.0,    100.0),
    'disopyramide':   (0.7,      0.100,   1.000,   10.000,  100.0),
    'dofetilide':     (0.002,    0.0003,  0.0010,  0.0032,  0.0100),
    'ibutilide':      (0.1,      0.0001,  0.0010,  0.0100,  0.1000),
    'quinidine':      (3.0,      0.95,    3.00,    9.49,    30.00),
    'vandetanib':     (0.3,      0.01,    0.10,    1.00,    10.00),
    'astemizole':     (0.0003,   0.0001,  0.001,   0.01,    0.1),
    'chlorpromazine': (0.0345,   0.09507, 0.30043, 0.94937, 3.0),
    'cisapride':      (0.00258,  0.00317, 0.01001, 0.03165, 0.1),
    'clarithromycin': (1.206,    0.1,     1.0,     10.0,    100.0),
    'clozapine':      (0.071,    0.09507, 0.30043, 0.94937, 3.0),
    'domperidone':    (0.02,     0.003,   0.03,    0.3,     3.0),
    'droperidol':     (0.016,    0.03169, 0.10014, 0.31646, 1.0),
    'ondansetron':    (0.372,    0.03,    0.30,    3.00,    30.00),
    'pimozide':       (0.00043,  0.00095, 0.003,   0.00949, 0.03),
    'risperidone':    (0.0018,   0.00317, 0.01001, 0.03165, 0.1),
    'terfenadine':    (0.000286, 0.001,   0.01,    0.1,     1.0),
    'diltiazem':      (0.128,    0.01,    0.10,    1.00,    10.00),
    'loratadine':     (0.00045,  0.00095, 0.003,   0.00949, 0.03),
    'metoprolol':     (1.8,      3.16912, 10.0144, 31.6456, 100.0),
    'mexiletine':     (2.5,      0.1,     1.0,     10.0,    100.0),
    'nifedipine':     (0.0077,   0.001,   0.01,    0.1,     1.0),
    'nitrendipine':   (0.00302,  0.00951, 0.03004, 0.09494, 0.3),
    'ranolazine':     (1.948,    0.1,     1.0,     10.0,    100.0),
    'tamoxifen':      (0.021,    0.09507, 0.30043, 0.94937, 3.0),
    'verapamil':      (0.045,    0.001,   0.01,    0.1,     1.0),
}

def fit_hill(concs, blocks):
    c = np.asarray(concs, float)
    b = np.asarray(blocks, float)
    def res(p):
        ic50 = 10.0 ** p[0]
        h = p[1]
        return 100.0 / (1.0 + (ic50 / c) ** h) - b
    best = None
    for lg in np.linspace(-2, 7, 19):
        r = least_squares(res, [lg, 1.0], bounds=([-3, 0.1], [9, 5.0]))
        if best is None or r.cost < best.cost:
            best = r
    return float(10.0 ** best.x[0]), float(best.x[1])

def num(x):
    try:
        v = float(x)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None

def main():
    nc = {r['drug'].lower(): r for r in csv.DictReader(open(NEWCIPA))}
    ref = [r for r in csv.DictReader(open(REF)) if r['set'] != 'extra']
    assert len(ref) == 28

    # 1. White Oak Milnes (12 training from WO_hERG_block.csv, 16 validation from hERG_fitting/data/<drug>.csv)
    wo_tr_raw = collections.defaultdict(lambda: ([], []))
    for r in csv.DictReader(open(os.path.join(FDA_DIR, 'WO_hERG_block.csv'))):
        c = float(r['conc']) * (1000.0 if r['units'] == 'uM' else 1.0)
        wo_tr_raw[r['drug'].lower()][0].append(c)
        wo_tr_raw[r['drug'].lower()][1].append(float(r['block']))

    wo_fit = {}
    for d, (cs, bs) in wo_tr_raw.items():
        ic, h = fit_hill(cs, bs)
        wo_fit[d] = (ic, h, 'FDA/CiPA MV2018 Hill_Fitting/data/WO_hERG_block.csv (White Oak Milnes, sw10 end)')

    herg_dir = os.path.join(FDA_DIR, 'herg_data')
    for r in ref:
        d = r['drug'].lower()
        if d in wo_fit:
            continue
        p = os.path.join(herg_dir, f'{d}.csv')
        assert os.path.exists(p), f'Missing White Oak trace: {p}'
        by_ce = collections.defaultdict(list)
        for row in csv.DictReader(open(p)):
            if int(row['sweep']) == 10:
                by_ce[(float(row['conc']), row['exp'])].append((float(row['time']), float(row['frac'])))
        cs, bs = [], []
        for (c, exp), pts in by_ce.items():
            pts.sort()
            cs.append(c)
            bs.append((1.0 - pts[-1][1]) * 100.0)
        ic, h = fit_hill(cs, bs)
        wo_fit[d] = (ic, h, f'FDA/CiPA MV2018 hERG_fitting/data/{d}.csv (White Oak Milnes, sw10 end)')

    # 2. Manual patch-clamp Hill fits (training + validation)
    man_raw = collections.defaultdict(lambda: ([], []))
    for fn, src_label in [
        ('manual_trainingdrug_block.csv', 'FDA/CiPA MV2018 Hill_Fitting/data/manual_trainingdrug_block.csv (Crumb 2016)'),
        ('manual_validationdrug_block.csv', 'FDA/CiPA MV2018 Hill_Fitting/data/manual_validationdrug_block.csv (Li 2019)'),
    ]:
        for row in csv.DictReader(open(os.path.join(FDA_DIR, fn))):
            if row['channel'].lower() == 'herg':
                c = float(row['conc']) * (1000.0 if row['units'] == 'uM' else 1.0)
                man_raw[(row['drug'].lower(), src_label)][0].append(c)
                man_raw[(row['drug'].lower(), src_label)][1].append(float(row['block']))

    man_fit = {}
    for (d, src_label), (cs, bs) in man_raw.items():
        if d in nc:
            ic, h = fit_hill(cs, bs)
            man_fit[d] = (ic, h, src_label)

    out_rows = []
    for r in ref:
        d = r['drug'].lower()
        ncr = nc[d]
        ic_wo, h_wo, src_wo = wo_fit[d]
        ic_mn, h_mn, src_mn = man_fit[d]
        bcmax, bc1, bc2, bc3, bc4 = BLINOVA_TABLE_S2_UM[d]
        non_herg_src = (
            'FDA/CiPA MV2018 manual_trainingdrug_block.csv (Crumb 2016)'
            if r['set'] == 'training'
            else 'FDA/CiPA MV2018 manual_validationdrug_block.csv (Li 2019)'
        )
        out_rows.append(dict(
            drug=d, set=r['set'], tdp_class=r['tdp_class'],
            cmax_free_nM=float(ncr['therapeutic']),
            cmax_blinova_nM=round(bcmax * 1000.0, 4),
            cmax_source='FDA/CiPA MV2018 AP_simulation/data/newCiPA.csv (therapeutic)',
            herg_wo_ic50_nM=round(ic_wo, 4), herg_wo_h=round(h_wo, 4), herg_wo_source=src_wo,
            herg_man_ic50_nM=round(ic_mn, 4), herg_man_h=round(h_mn, 4), herg_man_source=src_mn,
            herg_wendy_old_nM=float(ncr['wendyhERGIC50']),
            ical_ic50_nM=num(ncr['CaLIC50']) or '', ical_h=num(ncr['CaLh']) or '',
            ina_ic50_nM=num(ncr['Peak_sodiumIC50']) or '', ina_h=num(ncr['Peak_sodiumh']) or '',
            inal_ic50_nM=num(ncr['Late_sodiumIC50']) or '', inal_h=num(ncr['Late_sodiumh']) or '',
            non_herg_source=non_herg_src,
            blinova_c1_nM=round(bc1 * 1000.0, 4), blinova_c2_nM=round(bc2 * 1000.0, 4),
            blinova_c3_nM=round(bc3 * 1000.0, 4), blinova_c4_nM=round(bc4 * 1000.0, 4),
            blinova_conc_source='Blinova et al. 2018 Cell Rep 24:3582 PMC6226030 Supplemental Table 2',
        ))

    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f'Wrote {OUT_CSV} ({len(out_rows)} drugs)')

if __name__ == '__main__':
    main()
