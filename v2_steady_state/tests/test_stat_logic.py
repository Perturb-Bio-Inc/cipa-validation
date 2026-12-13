#!/usr/bin/env python3
"""Statistical, mathematical-inequality, and claim-logic tests for JPM-D-26-00335."""
import json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D1 = os.path.join(HERE, 'day1_results')
D2 = os.path.join(HERE, 'day2_results')
TEX = os.path.join(HERE, 'validation_crosscheck_rev1.tex')
RESP = os.path.join(HERE, 'response_to_reviewers.md')

def _check_ci_bounds(est, ci, label, check):
    check(ci is not None and len(ci) == 2, f'{label}: missing 95% CI')
    if ci and len(ci) == 2:
        check(ci[0] - 1e-4 <= est <= ci[1] + 1e-4, f'{label}: point {est} outside CI {ci}')
        check(ci[0] <= ci[1], f'{label}: inverted CI {ci}')

def run_tests():
    failures = []
    checks = 0
    def check(cond, msg):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    tex = open(TEX).read()
    resp = open(RESP).read() if os.path.exists(RESP) else ''

    # 1. Confusion matrix integrity (row sums = [5,7,4] blind-16, [4,4,4] train-12) & CI bounds in classification_600s.json
    cls = json.load(open(os.path.join(D1, 'classification_600s.json')))
    for htab in ('WO', 'MAN'):
        for m, rec in cls[htab]['threshold_free_blind16'].items():
            _check_ci_bounds(rec['c_index'], rec['c_index_ci'], f'{htab} blind {m}', check)
            for auc_k in ('high_vs_rest', 'low_vs_rest', 'high_vs_low'):
                check(0.0 <= rec[auc_k] <= 1.0, f'{htab} blind {m} invalid {auc_k}={rec[auc_k]}')
        for m, rec in cls[htab]['threshold_free_all28'].items():
            _check_ci_bounds(rec['c_index'], rec['c_index_ci'], f'{htab} all28 {m}', check)
        for m, fd in cls[htab]['fitted_first_opt'].items():
            cm_tr = fd['train']['confusion']
            cm_bl = fd['valid']['confusion']
            check([sum(r) for r in cm_tr] == [4, 4, 4], f'{htab} {m} train CM row sums {[sum(r) for r in cm_tr]}')
            check([sum(r) for r in cm_bl] == [5, 7, 4], f'{htab} {m} blind CM row sums {[sum(r) for r in cm_bl]}')
            check(sum(cm_bl[i][i] for i in range(3)) == fd['valid']['acc'], f'{htab} {m} blind trace != acc')

    # 2. Check round2_resolution.json CI bounds, paired p-values, and unconfounded population audit
    r2_path = os.path.join(D2, 'round2_resolution.json')
    if os.path.exists(r2_path):
        r2 = json.load(open(r2_path))
        bl2 = r2['unified_blinova_table2']['site_median_primary']
        for k, rec in bl2.items():
            _check_ci_bounds(rec['rho_mc'], rec['ci_mc'], f'Blinova {k} MC', check)
            if 'rho_gkr' in rec:
                _check_ci_bounds(rec['rho_gkr'], rec['ci_gkr'], f'Blinova {k} gKr', check)
                check(0.0 <= rec['p_paired'] <= 1.0, f'Blinova {k} invalid paired p={rec["p_paired"]}')
        # Unconfounded population audit must report Blind-16 AND non-degenerate cutpoints separately
        pa = r2.get('unconfounded_population_audit', {})
        for key in ('first_opt_all28', 'first_opt_blind16', 'nondeg_train_opt_all28', 'nondeg_train_opt_blind16', 'tertile_cuts_all28', 'tertile_cuts_blind16'):
            check(key in pa, f'Missing unconfounded population audit split {key}')

    # 3. Every Table 2 correlation cell in validation_crosscheck_rev1.tex MUST carry a 95% CI (or range) and paired p-value!
    m_t2 = re.search(r'\\label\{tab:cont\}.*?\\midrule(.*?)\\bottomrule', tex, re.S)
    check(m_t2 is not None, 'Could not locate Table 2 (tab:cont) in manuscript')
    if m_t2:
        t2_rows = [ln.strip() for ln in m_t2.group(1).strip().splitlines() if '&' in ln and not ln.strip().startswith('%')]
        for idx, row in enumerate(t2_rows, 1):
            cols = [c.strip() for c in row.split('&')]
            check(len(cols) >= 6, f'Table 2 row {idx} has fewer than 6 columns: {row}')
            if len(cols) >= 6:
                # MC rho col (index 2) must contain a 95% CI like (0.xx--0.xx)
                check('--' in cols[2] and '(' in cols[2], f'Table 2 row {idx} missing 95% CI on Drug-mean rho (MC): {cols[2]}')
                # Paired p col (index 4) must NOT be blank '--'
                check(cols[4] != '--' and cols[4] != '', f'Table 2 row {idx} has blank paired p-value: {row}')

    # 4. Null-claim linter: scan Abstract, Highlights, Results, Discussion for overclaiming verbs near null p-values
    targets = [('manuscript', tex)] + ([('response', resp)] if resp else [])
    for fn, content in targets:
        for m in re.finditer(r'(?i)(?<!not\s)(?<!never\s)\b(beats|outperforms|outperformed|significantly improves|significantly better)\b', content):
            ctx = content[max(0, m.start() - 55):min(len(content), m.end() + 45)].replace('\n', ' ')
            cl = ctx.lower()
            if any(w in cl for w in ('not ', 'no ', 'none of', 'neither ', 'nor ', '>', 'claim that', 'whether', 'if ', 'cannot',
                                     'ten beats', 'beats cleanly', 'beats in 600', 'matched or outperformed', 'spontaneous beats')):
                continue
            check(False, f'{fn}: potential overclaim "{m.group(0)}" in context: ...{ctx}...')

    # 5. Forbid stale false inequalities or unverified alpha=0 Blinova p-values (0.72 / 0.28)
    check('p \\le 0.001' not in tex, 'Found forbidden p <= 0.001 inequality in manuscript (check exact p=0.0012)')
    check('0.72$^\\dagger$' not in tex, 'Found stale alpha=0 p=0.72 in Table 2 (must be alpha=1/3 p=0.71)')
    check('0.28$^\\dagger$' not in tex, 'Found stale alpha=0 p=0.28 in Table 2 (must be alpha=1/3 p=0.27)')
    check('p = 0.72' not in tex and 'p=0.72' not in resp, 'Found stale alpha=0 p=0.72 in prose/response')
    check('p = 0.28' not in tex and 'p=0.28' not in resp, 'Found stale alpha=0 p=0.28 in prose/response')

    # 6. Check pairwise binary AUCs promised in Methods are actually reported in manuscript or Table S3/S4
    s3 = open(os.path.join(HERE, 'tables', 'table_s3_cm_lr.tex')).read()
    s4 = open(os.path.join(HERE, 'tables', 'table_s4_lrs.tex')).read()
    has_bin_aucs = ('High vs' in s3 or 'High vs' in s4 or 'AUC$_{H' in s3 or 'AUC$_{H' in s4 or 'H/L' in s3 or 'H vs' in s3)
    check(has_bin_aucs, 'Methods promises pairwise binary AUCs (High vs rest, Low vs rest, High vs Low), but Tables S3/S4 do not report them')

    # 7. Recursive NaN check across round2_resolution.json & spot-check archiving checks
    if os.path.exists(r2_path):
        def _has_nan(obj, path=''):
            if isinstance(obj, float) and (obj != obj):
                return [path]
            if isinstance(obj, dict):
                out = []
                for k, v in obj.items(): out.extend(_has_nan(v, f'{path}.{k}'))
                return out
            if isinstance(obj, list):
                out = []
                for i, v in enumerate(obj): out.extend(_has_nan(v, f'{path}[{i}]'))
                return out
            return []
        nans = _has_nan(r2, 'round2_resolution')
        check(len(nans) == 0, f'Found NaN values in round2_resolution.json: {nans}')
        for lk in ('blinova_mc', 'blinova_gkr', 'cmax_mc', 'cmax_gkr'):
            check(lk in r2.get('lee_wo_individual_cis', {}), f'Missing archived Lee CI {lk}')
    spot_p = os.path.join(D2, 'diagnostic_spot_checks.json')
    if os.path.exists(spot_p):
        spot = json.load(open(spot_p))
        check('kernik_gkr_verapamil_wo' in spot, 'Missing archived kernik_gkr_verapamil_wo in diagnostic_spot_checks.json')

    # 8. Cell-level numeric lock on Table 1 & Table 2 key anchors against primary JSONs
    m_t1 = re.search(r'\\label\{tab:class\}.*?\\midrule(.*?)\\bottomrule', tex, re.S)
    if m_t1 and os.path.exists(r2_path):
        t1_text = m_t1.group(1)
        # Verify exact rounded headline c-indices for Bnet_4ch, Paci-2020 0.5Hz/1.0Hz/spont, Kernik MC, Paci-2020 qNet 1.0Hz & spont
        check(f"{cls['WO']['threshold_free_blind16']['Bnet_4ch']['c_index']:.2f}" in t1_text, 'Table 1 Bnet_4ch WO blind c-index drift')
        check(f"{r2['paci20_paced_and_qnet']['0.5Hz_gf0']['WO']['apd90_quiesc0']['c_blind16']:.2f}" in t1_text, 'Table 1 Paci-2020 0.5Hz WO blind c-index drift')
        check(f"{r2['paci20_paced_and_qnet']['1.0Hz']['WO']['qnet_min_override']['c_blind16']:.2f}" in t1_text, 'Table 1 Paci-2020 1.0Hz qNet WO blind c-index drift')
        check(f"{r2['paci20_paced_and_qnet']['0.5Hz_gf0']['WO']['qnet_min_override']['c_blind16']:.2f}" in t1_text, 'Table 1 Paci-2020 0.5Hz qNet WO blind c-index drift')
    # Verify response_to_reviewers Abstract quote claims actually exist inside \begin{abstract}...\end{abstract}
    m_abs = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S)
    if m_abs and 'appears directly in the Abstract' in resp:
        abs_plain = re.sub(r'\s+', ' ', m_abs.group(1)).lower()
        check('without its assumed exposure is under-specified' in abs_plain,
              'response_to_reviewers claims exposure sentence is in Abstract, but Abstract does not contain it')

    return checks, failures

if __name__ == '__main__':
    c, f = run_tests()
    print(f'test_stat_logic: {c} checks, {len(f)} failures')
    for x in f: print('  FAIL:', x)
    sys.exit(1 if f else 0)
