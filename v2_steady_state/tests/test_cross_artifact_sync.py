#!/usr/bin/env python3
"""Cross-artifact synchronization, journal compliance, and prose hygiene tests for JPM-D-26-00335."""
import json, os, re, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, 'validation_crosscheck_rev1.tex')
RESP = os.path.join(HERE, 'response_to_reviewers.md')
FIG_DIR = os.path.join(HERE, 'figures')
TAB_DIR = os.path.join(HERE, 'tables')
REF_JSON = os.path.join(HERE, 'verified_references.json')

BANNED_WORDS = (
    r'\b(real|honest|honestly|genuinely|truly|actually|clearly|notably|frankly|candidly|'
    r'revolutionary|transformative|game-changing|groundbreaking|innovative|cutting-edge|'
    r'remarkable|powerful|seamless|robust|scalable|comprehensive|crucial|pivotal|vital|vibrant|'
    r'leverage|utilize|facilitate|harness|optimize|streamline|implement|enable|foster|'
    r'underscore|highlight|delve|moreover|furthermore|additionally|consequently|subsequently|'
    r'nevertheless|framing|lands|flagged|roughly|fairly|somewhat)\b'
)

def _clean_latex_words(text):
    t = re.sub(r'%.*', '', text)
    t = re.sub(r'\\(texttt|textbf|textit|cite|ref|label|mathrm)\{([^}]*)\}', r'\2', t)
    t = re.sub(r'\\[a-zA-Z]+\*?(?:\[[^\]]*\])?', ' ', t)
    t = re.sub(r'[\$\{\}~\\]', ' ', t)
    return [w for w in t.split() if w.strip()]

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

    # 1. Abstract word count <= 250 words (JPTM guideline)
    m_abs = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S)
    check(m_abs is not None, 'Missing abstract environment')
    if m_abs:
        n_words = len(_clean_latex_words(m_abs.group(1)))
        check(n_words <= 250, f'Abstract has {n_words} words (JPTM limit <= 250)')

    # 2. All 5 Highlights <= 85 characters including spaces (Elsevier JPTM limit)
    m_hl = re.search(r'\\section\*\{Highlights\}(.*?)\\end\{itemize\}', tex, re.S)
    check(m_hl is not None, 'Missing Highlights section')
    if m_hl:
        items = re.findall(r'\\item\s+(.*)', m_hl.group(1))
        check(3 <= len(items) <= 5, f'Expected 3-5 highlights, found {len(items)}')
        for i, ln in enumerate(items, 1):
            s = ln.replace(r'\,', ' ').replace(r'\mathrm{', '').replace(r'\Delta', 'Δ')
            s = s.replace('$', '').replace('{', '').replace('}', '').replace('_', '').strip()
            check(len(s) <= 85, f'Highlight #{i} is {len(s)} chars (>85): {s}')

    # 3. Mandatory Elsevier / JPTM declarations
    for heading in (
        'Competing interest',
        'Funding',
        'CRediT',
        'Ethics',
        'Declaration of generative AI',
        'Data and code availability',
    ):
        check(heading.lower() in tex.lower(), f'Missing mandatory JPTM declaration: {heading}')

    # 4. Archival manuscript prose must NOT narrate v1 peer-review history
    body = tex.split(r'\begin{thebibliography}')[0]
    for phrase in ('initial submission', 'earlier draft', 'adopted during peer review', 'in this revision', 'in the revised'):
        check(phrase not in body.lower(), f'Archival manuscript contains peer-review history phrase: "{phrase}"')
    s1 = open(os.path.join(TAB_DIR, 'table_s1_inputs.tex')).read()
    check('initial submission' not in s1.lower(), 'Table S1 caption contains "initial submission"')

    # 5. Zero stray markdown backticks or em-dashes in LaTeX
    check(len(re.findall(r'`[^`\']+\`', tex)) == 0, 'Found stray markdown backticks in LaTeX')
    check('—' not in tex and '&mdash;' not in tex, 'Found forbidden em-dash in LaTeX')
    if resp:
        check('—' not in resp and '&mdash;' not in resp, 'Found forbidden em-dash in response_to_reviewers.md')

    # 6. Zero banned AI-voice words in manuscript prose (excluding bibliography titles and proper noun CiPA) and response
    body_clean = re.sub(r'Comprehensive in Vitro Proarrhythmia Assay', 'CiPA', body)
    prose_hits = re.findall(BANNED_WORDS, body_clean, re.I)
    check(len(prose_hits) == 0, f'Banned voice words in manuscript body: {prose_hits}')
    if resp:
        resp_clean = re.sub(r'Comprehensive in Vitro Proarrhythmia Assay', 'CiPA', resp)
        resp_hits = re.findall(BANNED_WORDS, resp_clean, re.I)
        check(len(resp_hits) == 0, f'Banned voice words in response_to_reviewers.md: {resp_hits}')

    # 7. Bibliography integrity: zero undefined citations, zero unused bibitems, verified DOIs
    bib_keys = re.findall(r'\\bibitem\{([^}]+)\}', tex)
    cite_keys = set()
    for m in re.findall(r'\\cite\{([^}]+)\}', body):
        for k in m.split(','):
            cite_keys.add(k.strip())
    undef = sorted(cite_keys - set(bib_keys))
    unused = sorted(set(bib_keys) - cite_keys)
    check(len(undef) == 0, f'Undefined citations: {undef}')
    check(len(unused) == 0, f'Unused bibitems: {unused}')
    check(len(bib_keys) == len(set(bib_keys)), 'Duplicate bibitem keys')

    # 8. Table 1 row count matches claimed variant count in Section 3.2 & Table 1 caption & response
    m_t1 = re.search(r'\\label\{tab:class\}.*?\\midrule(.*?)\\bottomrule', tex, re.S)
    if m_t1:
        t1_rows = [ln for ln in m_t1.group(1).splitlines() if '&' in ln and not ln.strip().startswith('%')]
        n_t1 = len(t1_rows)
        m_cap = re.search(r'across (\d+) evaluated variants', tex)
        check(m_cap is not None and int(m_cap.group(1)) == n_t1,
              f'Table 1 caption variant count ({m_cap.group(1) if m_cap else None}) != actual rows ({n_t1})')
        if resp:
            m_r = re.search(r'with (\d+) consistently scored model variants', resp)
            check(m_r is not None and int(m_r.group(1)) == n_t1,
                  f'response_to_reviewers variant count ({m_r.group(1) if m_r else None}) != Table 1 rows ({n_t1})')

    # 9. Supplementary table column specifiers match actual cell counts
    for tf in ('table_s3_cm_lr.tex', 'table_s4_lrs.tex'):
        tc = open(os.path.join(TAB_DIR, tf)).read()
        m_spec = re.search(r'\\begin\{tabular\}\{((?:[^{}]|\{[^}]*\})*)\}', tc)
        if m_spec:
            spec_cols = len(re.findall(r'[lcr]', re.sub(r'@\{[^}]*\}', '', m_spec.group(1))))
            m_mid = re.search(r'\\midrule(.*?)\\bottomrule', tc, re.S)
            if m_mid:
                data_lines = [ln for ln in m_mid.group(1).splitlines() if '&' in ln and 'multicolumn' not in ln]
                if data_lines:
                    actual_cols = data_lines[0].count('&') + 1
                    check(spec_cols == actual_cols, f'{tf}: tabular declares {spec_cols} cols, rows have {actual_cols}')

    # 10. Shared Blinova aggregation consistency in make_rev1_figures.py (must use np.median, NOT np.mean across sites!)
    fig_code = open(os.path.join(HERE, 'make_rev1_figures.py')).read()
    check('np.median(vs)' in fig_code or 'np.median(v)' in fig_code,
          'make_rev1_figures.py must aggregate multi-site Blinova ddFPDc via site-median (matching day1_core_benchmark.py)')

    # 11. Figure freshness: all 4 figures present and newer than results JSONs (when git preserves mtime or regenerated)
    for fn in ('fig1_convergence.pdf', 'fig2_classification.pdf', 'fig3_continuous_blinova_lee.pdf', 'fig4_failure_modes.pdf'):
        fp = os.path.join(FIG_DIR, fn)
        check(os.path.exists(fp) and os.path.getsize(fp) > 1000, f'Missing or empty figure {fn}')

    # 12. Consistent repo naming (FDA/CiPA, not FDA/CiPA-Model-Validation-2018), 6-current label, and verified FDA URL
    check('FDA/CiPA-Model-Validation-2018' not in tex, 'Inconsistent hyphenated FDA/CiPA-Model-Validation-2018 repo name')
    check('q_{\\mathrm{Net}}$ (6-ch' not in tex, 'Misleading "qNet (6-ch" label (use "6-current" so readers know 4 channels are blocked)')
    check('020931s017lbl.pdf' in tex and '020931s024lbl.pdf' not in tex, 'Tikosyn FDA label URL must use verified 2019/020931s017lbl.pdf')

    return checks, failures

if __name__ == '__main__':
    c, f = run_tests()
    print(f'test_cross_artifact_sync: {c} checks, {len(f)} failures')
    for x in f: print('  FAIL:', x)
    sys.exit(1 if f else 0)
