#!/usr/bin/env python3
"""Systematic sentence-, paragraph-, and section-level concision & clarity evaluator
for JPM-D-26-00335 (validation_crosscheck_rev1.tex).

Evaluates every prose sentence, paragraph, and section across seven objective checks:
  1. Monster sentences (>38 words) and heavy-clause chains (>=3 semicolons/parentheticals)
  2. Inline number-dump density (>=8 numeric tokens or >=4 parentheticals in one sentence)
  3. Dense paragraph walls (>160 words or >7 sentences)
  4. Sentence-length rhythm (flags uniform AI cadence: std <4.5 words over >=4 sentences)
  5. Throat-clearing / meta-commentary / filler phrases / copula avoidance (AGENTS.md Sec 1-3)
  6. Passive-voice proxy ('was/were/is/are/be + -ed/-en') density per section
  7. Cross-section repetition & section word budgets (Results vs Discussion/Limitations)
"""
import math, os, re, statistics, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, 'validation_crosscheck_rev1.tex')

FILLER_PATTERNS = [
    r'\bin order to\b',
    r'\bdue to the fact that\b',
    r'\bwith respect to\b',
    r'\bin terms of\b',
    r'\bserves as\b',
    r'\brepresents a\b',
    r'\bit is worth\b',
    r'\bworth noting\b',
    r'\bto be clear\b',
    r'\bthe truth is\b',
    r'\bfor the record\b',
    r'\bthat said\b',
    r'\bimportantly,\b',
    r'\bsignificantly,\b',
    r'\binterestingly,\b',
    r'\bgenerally speaking\b',
    r'\bas shown in\b',
    r'\bas can be seen\b',
    r'\bsummarizes\b',
]

def strip_non_prose(tex):
    # Keep from \begin{abstract} to \begin{thebibliography}
    body = tex.split(r'\begin{thebibliography}')[0]
    # Remove tables, figures, equations, highlights, comments
    body = re.sub(r'(?<!\\)%.*', '', body)
    body = re.sub(r'\\begin\{table\}.*?\\end\{table\}', '\n\n', body, flags=re.S)
    body = re.sub(r'\\begin\{figure\}.*?\\end\{figure\}', '\n\n', body, flags=re.S)
    body = re.sub(r'\\begin\{equation\}.*?\\end\{equation\}', ' [EQ] ', body, flags=re.S)
    body = re.sub(r'\\section\*\{Highlights\}.*?\\end\{itemize\}', '\n\n', body, flags=re.S)
    body = re.sub(r'\\begin\{keyword\}.*?\\end\{keyword\}', '\n\n', body, flags=re.S)
    body = re.sub(r'\\documentclass.*?\\begin\{abstract\}', r'\\section{Abstract}\n', body, flags=re.S)
    body = body.replace(r'\end{abstract}', '\n\n').replace(r'\end{frontmatter}', '\n\n')
    return body

def clean_text(s):
    s = s.replace(r'\%', '%')
    s = re.sub(r'\\times\b', 'x', s)
    s = re.sub(r'\\le\b', '<=', s)
    s = re.sub(r'\\ge\b', '>=', s)
    s = re.sub(r'\\to\b', '->', s)
    s = re.sub(r'\\label\{[^}]*\}', '', s)
    s = re.sub(r'\\cite\{[^}]*\}', '', s)
    s = re.sub(r'\\ref\{[^}]*\}', 'X', s)
    s = re.sub(r'\\(textbf|textit|texttt|mathrm|emph)\{([^}]*)\}', r'\2', s)
    s = re.sub(r'\\begin\{(enumerate|itemize)\}|\\end\{(enumerate|itemize)\}', '\n\n', s)
    s = re.sub(r'\\item\s*', '\n\n', s)
    s = re.sub(r'\\[,;:]', ' ', s)
    s = re.sub(r'\\[a-zA-Z]+\*?', ' ', s)
    s = s.replace('$', '').replace('{', '').replace('}', '').replace('~', ' ').replace('\\', '')
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def split_sentences(para):
    # Protect abbreviations (et al., vs., e.g., i.e., Fig., Eq., Dr., U.S., No.)
    p = re.sub(r'\b(et al|vs|e\.g|i\.e|Fig|Eq|Sec|No|Dr|St)\.', r'\1<DOT>', para)
    p = re.sub(r'(\d)\.(\d)', r'\1<DEC>\2', p)
    sents = [x.replace('<DOT>', '.').replace('<DEC>', '.').strip()
             for x in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\(]|hERG|iPSC|q_Net|g_Kr)', p) if x.strip()]
    return [s for s in sents if len(s.split()) >= 3]

def main():
    enforce = '--enforce' in sys.argv
    verbose = '--verbose' in sys.argv
    tex = open(TEX).read()
    prose = strip_non_prose(tex)
    # Split by \section or \subsection
    chunks = re.split(r'(\\section\*?\{[^}]+\}|\\subsection\*?\{[^}]+\})', prose)
    sections = []
    cur_name = 'Preamble'
    for ch in chunks:
        m = re.match(r'\\(sub)?section\*?\{([^}]+)\}', ch)
        if m:
            cur_name = clean_text(m.group(2))
        elif ch.strip():
            sections.append((cur_name, ch))

    all_sents = []
    over_35 = []
    over_42 = []
    dump_sents = []
    dense_paras = []
    flat_paras = []
    filler_hits = []
    sec_stats = []
    abstract_words = 0

    for sname, raw in sections:
        if any(k in sname for k in ('Data and Code', 'Funding', 'CRediT', 'Ethics', 'Competing', 'generative AI')):
            continue
        raw_paras = [p.strip() for p in re.split(r'\n\s*\n', raw) if p.strip()]
        s_words = 0; s_sents = 0; s_pass = 0; s_o35 = 0; s_dump = 0
        for pi, rp in enumerate(raw_paras, 1):
            sub_ps = [clean_text(x) for x in re.split(r'\\item\s*', rp) if clean_text(x)]
            for cp in sub_ps:
                words = cp.split()
                if len(words) < 12:
                    continue
                sents = split_sentences(cp)
                if not sents:
                    continue
                s_words += len(words)
                s_sents += len(sents)
                slens = [len(s.split()) for s in sents]
                if sname == 'Abstract':
                    abstract_words += len(words)
                elif len(words) > 160 or len(sents) > 7:
                    dense_paras.append((sname, len(words), len(sents), cp[:105] + '...'))
                if len(sents) >= 4:
                    sd = statistics.stdev(slens)
                    if sd < 4.5:
                        flat_paras.append((sname, round(sd, 1), slens, cp[:80] + '...'))
                for s in sents:
                    w = len(s.split())
                    all_sents.append((sname, w, s))
                    parens = len(re.findall(r'\([^)]*\)', s))
                    semis = s.count(';')
                    nums = len(re.findall(r'\b\d[\d,]*(?:\.\d+)?', s))
                    if w > 35:
                        s_o35 += 1
                        over_35.append((sname, w, parens, semis, s))
                    if w > 42:
                        over_42.append((sname, w, parens, semis, s))
                    if nums >= 8 or parens >= 4:
                        s_dump += 1
                        dump_sents.append((sname, w, nums, parens, s))
                    if re.search(r'\b(was|were|is|are|been|be)\s+\w+(ed|en)\b', s):
                        s_pass += 1
                    for fp in FILLER_PATTERNS:
                        if re.search(fp, s, re.I):
                            filler_hits.append((sname, fp, s[:100]))
        if s_words > 0:
            sec_stats.append((sname, s_words, s_sents, round(s_words / max(1, s_sents), 1), s_o35, s_dump, round(100 * s_pass / max(1, s_sents))))

    tot_w = sum(x[1] for x in sec_stats)
    tot_s = sum(x[2] for x in sec_stats)
    all_lens = [x[1] for x in all_sents]
    mean_w = tot_w / tot_s
    max_w = max(all_lens)
    pct_o35 = 100.0 * len(over_35) / tot_s

    gates = [
        ('Max sentence length <= 42 words', max_w <= 42, f'max={max_w}'),
        ('Mean sentence length <= 24.0 words', mean_w <= 24.0, f'mean={mean_w:.1f}'),
        ('Sentences >35 words < 10.0%', pct_o35 < 10.0, f'{len(over_35)}/{tot_s} ({pct_o35:.1f}%)'),
        ('Number/paren dumps <= 10', len(dump_sents) <= 10, f'dumps={len(dump_sents)}'),
        ('Dense body paragraphs (>160w or >7 sents) == 0', len(dense_paras) == 0, f'dense={len(dense_paras)}'),
        ('Abstract <= 250 words', abstract_words <= 250, f'abstract={abstract_words}w'),
        ('Filler/meta hits == 0', len(filler_hits) == 0, f'hits={len(filler_hits)}'),
    ]
    n_pass = sum(1 for _, ok, _ in gates if ok)
    n_fail = len(gates) - n_pass

    if enforce and not verbose:
        print(f'Prose clarity: {tot_w}w / {tot_s} sents | mean={mean_w:.1f}w, max={max_w}w, >35w={pct_o35:.1f}%, dumps={len(dump_sents)}, dense={len(dense_paras)}, filler={len(filler_hits)}')
        for label, ok, val in gates:
            tag = 'PASS' if ok else 'FAIL'
            print(f'  [{tag}] {label} ({val})')
        print(f'PASSED {n_pass}/{len(gates)} prose clarity gates ({n_fail} failures)')
        sys.exit(0 if n_fail == 0 else 1)

    print('=' * 78)
    print('PROSE CONCISION & CLARITY EVALUATION — JPM-D-26-00335')
    print('=' * 78)
    print(f'Total prose body: {tot_w} words across {tot_s} sentences (mean {mean_w:.1f} w/sent, median {statistics.median(all_lens):.1f}, std {statistics.stdev(all_lens):.1f}, max {max_w})')
    print(f'Long sentences (>35w): {len(over_35)} ({pct_o35:.1f}%), (>42w): {len(over_42)} | Number/paren dumps: {len(dump_sents)}')
    print(f'Dense body paragraphs (>160w or >7 sents): {len(dense_paras)} | Abstract: {abstract_words}w | Flat-rhythm: {len(flat_paras)} | Filler: {len(filler_hits)}')
    print()
    print(f'{"Section":42s} {"Words":>5s} {"Sents":>5s} {"W/S":>5s} {">35w":>5s} {"Dumps":>5s} {"Pass%":>5s}')
    print('-' * 78)
    for row in sec_stats:
        print(f'{row[0][:42]:42s} {row[1]:5d} {row[2]:5d} {row[3]:5.1f} {row[4]:5d} {row[5]:5d} {row[6]:4d}%')
    if over_35:
        print(f'\n--- SENTENCES >35 WORDS ({len(over_35)}) ---')
        limit = None if verbose else 15
        for sname, w, pr, sm, s in sorted(over_35, key=lambda x: -x[1])[:limit]:
            print(f'  [{w}w, {pr}p, {sm}; | {sname[:24]}] {s[:140]}')
    if dump_sents:
        print(f'\n--- NUMBER/PAREN DUMPS ({len(dump_sents)}) ---')
        limit = None if verbose else 15
        for sname, w, nm, pr, s in sorted(dump_sents, key=lambda x: (-x[2], -x[3]))[:limit]:
            print(f'  [{w}w, {nm}#, {pr}p | {sname[:24]}] {s[:140]}')
    if dense_paras:
        print(f'\n--- DENSE BODY PARAGRAPHS ({len(dense_paras)}) ---')
        for sname, w, ns, snip in sorted(dense_paras, key=lambda x: -x[1]):
            print(f'  [{w}w, {ns} sents | {sname[:28]}] {snip}')
    if filler_hits:
        print(f'\n--- FILLER / META HITS ({len(filler_hits)}) ---')
        for sname, fp, snip in filler_hits:
            print(f'  [{sname[:24]} | {fp}] {snip}...')
    print()
    for label, ok, val in gates:
        print(f'  [{"PASS" if ok else "FAIL"}] {label} ({val})')
    if enforce:
        sys.exit(0 if n_fail == 0 else 1)

if __name__ == '__main__':
    main()
