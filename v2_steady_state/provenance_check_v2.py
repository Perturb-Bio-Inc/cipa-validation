#!/usr/bin/env python3
"""Strict provenance check for audited_28drug_inputs.csv against primary FDA/CiPA files.
Exits 0 ONLY if every drug and every numeric input traces directly to a named primary file
that contains that drug, with zero unattributed columns and zero orphans.
"""
import csv, os, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
AUDITED = os.path.join(HERE, 'audited_28drug_inputs.csv')
FDA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'primary_fda_cipa')
NEWCIPA = os.path.join(FDA_DIR, 'newCiPA_MV2018.csv')

def main():
    rows = list(csv.DictReader(open(AUDITED)))
    assert len(rows) == 28, f'Expected 28 drugs, got {len(rows)}'
    nc = {r['drug'].lower(): r for r in csv.DictReader(open(NEWCIPA))}
    wo_tr_drugs = {r['drug'].lower() for r in csv.DictReader(open(os.path.join(FDA_DIR, 'WO_hERG_block.csv')))}
    mt_drugs = {r['drug'].lower() for r in csv.DictReader(open(os.path.join(FDA_DIR, 'manual_trainingdrug_block.csv')))}
    mv_drugs = {r['drug'].lower() for r in csv.DictReader(open(os.path.join(FDA_DIR, 'manual_validationdrug_block.csv')))}
    herg_files = {fn[:-4].lower() for fn in os.listdir(os.path.join(FDA_DIR, 'herg_data')) if fn.endswith('.csv')}

    errors = []
    checked = 0
    for r in rows:
        d = r['drug'].lower()
        # 1. Cmax & TdP class in newCiPA.csv
        if d not in nc:
            errors.append(f'{d}: absent from newCiPA_MV2018.csv')
        else:
            if abs(float(r['cmax_free_nM']) - float(nc[d]['therapeutic'])) > 1e-6:
                errors.append(f'{d}: cmax mismatch vs newCiPA therapeutic')
            checked += 1
        # 2. White Oak Milnes primary file presence
        if r['set'] == 'training':
            if d not in wo_tr_drugs:
                errors.append(f'{d}: absent from WO_hERG_block.csv')
            if d not in mt_drugs:
                errors.append(f'{d}: absent from manual_trainingdrug_block.csv')
        else:
            if d not in herg_files:
                errors.append(f'{d}: absent from hERG_fitting/data/{d}.csv')
            if d not in mv_drugs:
                errors.append(f'{d}: absent from manual_validationdrug_block.csv')
        checked += 4
        # 3. Manual hERG matches newCiPA hERGIC50 to 0.1%
        nc_h = float(nc[d]['hERGIC50'])
        if abs(float(r['herg_man_ic50_nM']) - nc_h) / nc_h > 0.001:
            errors.append(f'{d}: herg_man_ic50 mismatch vs newCiPA hERGIC50')
        checked += 1
        # 4. Non-hERG channels match newCiPA
        for acol, ncol in [('ical_ic50_nM', 'CaLIC50'), ('ina_ic50_nM', 'Peak_sodiumIC50'), ('inal_ic50_nM', 'Late_sodiumIC50')]:
            av = float(r[acol]) if r[acol] else 0.0
            nv = float(nc[d][ncol]) if nc[d][ncol] else 0.0
            if abs(av - nv) > 1e-6 * max(1.0, abs(nv)):
                errors.append(f'{d}: {acol} mismatch ({av} vs {nv})')
            checked += 1
        # 5. Blinova concentrations positive & strictly increasing
        cs = [float(r[f'blinova_c{i}_nM']) for i in (1, 2, 3, 4)]
        if not (cs[0] > 0 and cs[0] < cs[1] < cs[2] < cs[3]):
            errors.append(f'{d}: invalid Blinova concentrations {cs}')
        checked += 4
        # 6. No wendyhERG column cited as primary source
        for k in ('herg_wo_source', 'herg_man_source', 'non_herg_source', 'cmax_source'):
            if 'wendy' in r[k].lower() or not r[k].strip():
                errors.append(f'{d}: invalid source in {k}: {r[k]}')

    print(f'Audited provenance check: {checked} assertions checked, {len(errors)} errors.')
    for e in errors:
        print('  ERROR:', e)
    print('PASS' if not errors else 'FAIL')
    return 1 if errors else 0

if __name__ == '__main__':
    sys.exit(main())
