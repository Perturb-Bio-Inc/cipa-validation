#!/usr/bin/env python3
"""Biophysical, ODE, and protocol invariant tests for JPM-D-26-00335."""
import csv, json, math, os, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D1 = os.path.join(HERE, 'day1_results')
D2 = os.path.join(HERE, 'day2_results')
AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')

def _hill(c, ic50, h):
    if ic50 is None or ic50 <= 0 or c <= 0:
        return 0.0
    return 1.0 / (1.0 + (ic50 / c) ** h)

def run_tests():
    failures = []
    checks = 0
    def check(cond, msg):
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    # 1. Hill equation mathematical invariants
    check(_hill(0.0, 10.0, 1.0) == 0.0, 'Hill(0) must equal 0')
    check(abs(_hill(10.0, 10.0, 1.3) - 0.5) < 1e-12, 'Hill(IC50) must equal 0.5')
    check(_hill(100.0, 10.0, 1.0) > _hill(1.0, 10.0, 1.0), 'Hill block must increase with concentration (not inverted)')
    for c in (0.1, 1.0, 10.0, 100.0):
        b = _hill(c, 5.0, 0.8)
        check(0.0 <= b <= 1.0, f'Hill block out of [0,1]: {b}')

    # 2. Baseline reproduction & steady-state convergence across ALL 3 ODE models
    conv = json.load(open(os.path.join(D1, 'convergence_summary.json')))
    check(abs(conv['baseline_600s']['apd90'] - 413.33) < 0.2, f"Kernik baseline APD90 drift: {conv['baseline_600s']['apd90']}")
    for row in conv['top5_1200s_check']:
        check(abs(row['diff_600_1200_ms']) <= 2.0, f"Kernik 600->1200s drift >2 ms on {row['drug']}: {row['diff_600_1200_ms']}")

    r2_path = os.path.join(D2, 'round2_resolution.json')
    check(os.path.exists(r2_path), 'Missing day2_results/round2_resolution.json')
    if not os.path.exists(r2_path):
        return checks, failures
    r2 = json.load(open(r2_path))

    # Kernik drug-free baseline 10s vs 600s drift must be negligible (< 1 ms)
    check(abs(r2['baselines']['kernik_base_drift_10_600_ms']) < 1.0,
          f"Kernik drug-free baseline drifted {r2['baselines']['kernik_base_drift_10_600_ms']} ms")

    # Paci-2013 & Paci-2020 600s -> 1200s convergence check (Paci-2020 <=2 ms; Paci-2013 state stability + residual drift disclosed)
    for model_name in ('Paci-2013', 'Paci-2020'):
        rows = r2['paci_convergence_600_1200s'][model_name]
        check(len(rows) == 5, f'{model_name} must check 5 top drifters at 1200s')
        for row in rows:
            check(row['state_600'] == row['state_1200'], f"{model_name} state changed 600->1200s on {row['drug']}")
            if model_name == 'Paci-2020' and row['diff_600_1200_ms'] is not None:
                check(abs(row['diff_600_1200_ms']) <= 2.0, f"{model_name} 600->1200s drift >2 ms on {row['drug']}: {row['diff_600_1200_ms']}")

    # 3. Shallow/steep Hill slope detector -> MUST have fixed h=1.0 ODE sensitivity archived!
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    shallow = [d['drug'] for d in drugs if float(d['herg_wo_h']) < 0.5]
    if shallow:
        check('fixed_h1_ode_sensitivity' in r2, f'Shallow WO Hill slopes {shallow} require fixed h=1.0 ODE sensitivity')
        for mkey in ('Kernik_MC_h1', 'Paci20_MC4_h1'):
            for htab in ('WO', 'MAN'):
                check(htab in r2['fixed_h1_ode_sensitivity'].get(mkey, {}),
                      f'Missing h=1.0 ODE sensitivity for {mkey} {htab}')

    # 4. Fixed-CL paced guard for beat-integrated qNet (no spontaneous-only qNet claims!)
    p20q = r2.get('paci20_paced_and_qnet', {})
    for proto in ('spont', '1.0Hz', '0.5Hz_gf0'):
        check(proto in p20q, f'Missing Paci-2020 protocol {proto} in round2_resolution.json')
        for htab in ('WO', 'MAN'):
            blk = p20q[proto][htab]
            for metric in ('qnet_min_override', 'qnet_min_raw', 'qnet_cipa_mean_override', 'qnet_cipa_mean_raw'):
                check(metric in blk, f'Missing Paci-2020 {proto} {htab} {metric}')
    check(r2['baselines']['paci20_1Hz']['captured'] is True, 'Paci-2020 1.0 Hz baseline failed 1:1 capture')
    check(r2['baselines']['paci20_0p5Hz_gf0']['captured'] is True, 'Paci-2020 0.5 Hz baseline failed 1:1 capture')

    # 5. Pacing capture audit on externally paced Kernik & Paci-2020
    for proto in ('1.0Hz', '0.5Hz_gf0'):
        check(p20q[proto]['WO']['n_capture_fails'] == 0,
              f"Paci-2020 {proto} WO had {p20q[proto]['WO']['n_capture_fails']} capture failures among beating states")
    kcap = r2['kernik_paced_capture_and_qnet']
    for proto in ('1.0Hz_gf0', '1.25Hz'):
        tot = kcap[proto]['n_beat_captured_1to1'] + kcap[proto]['n_collapse'] + kcap[proto]['n_quiescent']
        check(tot == 112, f'Kernik {proto} capture audit accounts for {tot}/112 doses')

    # 6. Edge-state sensitivity guards (collapse ceiling vs beating-only; quiescence->0 vs beating-only)
    bl2 = r2['unified_blinova_table2']['site_median_primary']
    check('kernik_spont_wo_beat_only' in bl2, 'Missing beating-only sensitivity for Blinova collapse ceiling')
    check('paci20_wo_beat_only' in bl2, 'Missing beating-only sensitivity for Paci-2020 Blinova quiescence')
    check('apd90_beat_only' in p20q['spont']['WO'], 'Missing beating-only sensitivity for Paci-2020 CiPA quiescence')

    # 7. Doss et al. (2012) baseline population calibration
    doss = json.load(open(os.path.join(D2, 'doss_population_audit.json')))
    check(doss['independent']['n_pass_doss'] == '20/20', 'Independent population failed Doss 2012 20/20 check')
    check(doss['correlated']['n_pass_doss'] == '20/20', 'Correlated population failed Doss 2012 20/20 check')

    return checks, failures

if __name__ == '__main__':
    c, f = run_tests()
    print(f'test_physics_invariants: {c} checks, {len(f)} failures')
    for x in f: print('  FAIL:', x)
    sys.exit(1 if f else 0)
