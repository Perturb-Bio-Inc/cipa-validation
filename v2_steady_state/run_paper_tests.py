#!/usr/bin/env python3
"""Unified Paper CI Test Runner for JPM-D-26-00335.
Runs all five deterministic test layers:
  1. provenance_check_v2.py (364 primary-input assertions)
  2. tests/test_physics_invariants.py
  3. tests/test_stat_logic.py
  4. tests/test_cross_artifact_sync.py
  5. tests/eval_prose_clarity.py --enforce
Exits 0 ONLY if every single assertion passes.
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = [
    ('Data Provenance', os.path.join(HERE, 'provenance_check_v2.py'), []),
    ('Physics Invariants', os.path.join(HERE, 'tests', 'test_physics_invariants.py'), []),
    ('Statistical & Claim Logic', os.path.join(HERE, 'tests', 'test_stat_logic.py'), []),
    ('Cross-Artifact & JPTM Sync', os.path.join(HERE, 'tests', 'test_cross_artifact_sync.py'), []),
    ('Prose Concision & Clarity', os.path.join(HERE, 'tests', 'eval_prose_clarity.py'), ['--enforce']),
]

def main():
    total_fail = 0
    print('=' * 68)
    print('JPM-D-26-00335 PAPER TEST SUITE')
    print('=' * 68)
    for name, path, args in TESTS:
        p = subprocess.run([sys.executable, path, *args], capture_output=True, text=True)
        status = 'PASS' if p.returncode == 0 else 'FAIL'
        if p.returncode != 0:
            total_fail += 1
        print(f'[{status}] {name}')
        for ln in (p.stdout + p.stderr).strip().splitlines():
            print('   ', ln)
    print('=' * 68)
    print('OVERALL:', 'ALL TESTS PASSED' if total_fail == 0 else f'{total_fail} SUITE(S) FAILED')
    sys.exit(0 if total_fail == 0 else 1)

if __name__ == '__main__':
    main()
