#!/usr/bin/env python3
"""Generate verified LaTeX supplementary tables directly from audited CSV and Day 1 JSON."""
import csv, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
AUDITED_CSV = os.path.join(HERE, 'audited_28drug_inputs.csv')
CLASS_JSON = os.path.join(HERE, 'day1_results', 'classification_600s.json')
OUT_DIR = os.path.join(HERE, 'tables')
os.makedirs(OUT_DIR, exist_ok=True)

def fmt_n(x, dec=1):
    if x is None or str(x).strip() == '':
        return '--'
    v = float(x)
    if v >= 1e5:
        return f'{v:.2e}'.replace('e+0', 'e').replace('e+', 'e')
    if v >= 1000:
        return f'{v:,.0f}'
    if v >= 10:
        return f'{v:.{dec}f}'
    return f'{v:.2f}'

def fmt_ch(ic, h):
    if ic is None or str(ic).strip() == '':
        return '--'
    hs = f'{float(h):.2f}' if (h is not None and str(h).strip() != '') else '1.00'
    return f'{fmt_n(ic)} ({hs})'

def main():
    drugs = list(csv.DictReader(open(AUDITED_CSV)))
    cls = json.load(open(CLASS_JSON))

    # --- Table S1: Full 28-drug audited pharmacological input table (with ALL Hill coefficients) ---
    lines = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{\textbf{Full audited pharmacological input panel for all 28 CiPA drugs.} '
        r'Free $C_{\max}$ is taken from \texttt{AP\_simulation/data/newCiPA.csv} (column \texttt{therapeutic}, FDA/CiPA Model-Validation-2018 commit \texttt{a0924b5}). '
        r'Primary hERG potency ($I_{\mathrm{Kr}}$ WO) is fitted to White Oak Milnes sweep-10 end-of-pulse block (\texttt{WO\_hERG\_block.csv} for 12 training drugs; \texttt{hERG\_fitting/data/*.csv} for 16 validation drugs). '
        r'Manual hERG ($I_{\mathrm{Kr}}$ Man) is fitted to \texttt{manual\_trainingdrug\_block.csv} (Crumb et al., 2016) and \texttt{manual\_validationdrug\_block.csv} (Li et al., 2019). '
        r'Non-hERG potencies and Hill coefficients ($I_{\mathrm{CaL}}$, peak $I_{\mathrm{Na}}$, $I_{\mathrm{NaL}}$) are from the same manual patch files; dashes denote absent or unmeasurable inhibition ($\mathrm{IC}_{50}=\infty$, 0\% block). '
        r'The deprecated \texttt{wendyhERGIC50} column from \texttt{newCiPA.csv} (unused by FDA\textquotesingle s \texttt{AP\_simulation.R}) is shown for auditability.}',
        r'\label{tab:s1_inputs}',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{2.8pt}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{@{}lllrrrrrrr@{}}',
        r'\toprule',
        r'Drug & Set & CiPA & $C_{\max}$ & $I_{\mathrm{Kr}}$ WO ($h$) & $I_{\mathrm{Kr}}$ Man ($h$) & Old Wendy & $I_{\mathrm{CaL}}$ ($h$) & $I_{\mathrm{Na}}$ ($h$) & $I_{\mathrm{NaL}}$ ($h$) \\',
        r' & & & (nM) & (nM) & (nM) & (nM) & (nM) & (nM) & (nM) \\',
        r'\midrule',
    ]
    for d in drugs:
        st = 'Tr' if d['set'] == 'training' else 'Val'
        cl = d['tdp_class'][:4] if d['tdp_class'] == 'Intermediate' else d['tdp_class']
        wo = fmt_ch(d['herg_wo_ic50_nM'], d['herg_wo_h'])
        mn = fmt_ch(d['herg_man_ic50_nM'], d['herg_man_h'])
        wd = fmt_n(d['herg_wendy_old_nM']) if float(d['herg_wendy_old_nM']) > 0 else '0'
        ca = fmt_ch(d['ical_ic50_nM'], d['ical_h'])
        na = fmt_ch(d['ina_ic50_nM'], d['ina_h'])
        nl = fmt_ch(d['inal_ic50_nM'], d['inal_h'])
        lines.append(f"{d['drug'].capitalize()} & {st} & {cl} & {fmt_n(d['cmax_free_nM'])} & {wo} & {mn} & {wd} & {ca} & {na} & {nl} \\\\")
    lines += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    open(os.path.join(OUT_DIR, 'table_s1_inputs.tex'), 'w').write('\n'.join(lines) + '\n')

    # --- Table S2: Concentration matching (1-4x CiPA free Cmax vs Blinova Supplemental Table 2) ---
    lines2 = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{\textbf{Per-drug nominal concentration comparison between the CiPA $1$--$4\times$ free $C_{\max}$ classification grid and the four concentrations tested in Blinova et al.\ (2018) Supplemental Table 2.} '
        r'Blinova concentrations ($c_1$--$c_4$) are nominal added concentrations in MEA assay medium; CiPA free $C_{\max}$ is clinical unbound plasma exposure (\texttt{newCiPA.csv} \texttt{therapeutic}). '
        r'Ratio shows $c_4$ divided by CiPA free $C_{\max}$. Across all four levels, Blinova concentrations span $0.001\times$ to $384.6\times$ (astemizole) CiPA free $C_{\max}$ and do not equal $1$--$4\times$ free $C_{\max}$.}',
        r'\label{tab:s2_concs}',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{@{}llrrrrrr@{}}',
        r'\toprule',
        r'Drug & CiPA & Free $C_{\max}$ & Blinova $C_{\max}$ & $c_1$ & $c_2$ & $c_3$ & $c_4$ (ratio to CiPA $C_{\max}$) \\',
        r' & & (nM) & (nM) & (nM) & (nM) & (nM) & (nM) \\',
        r'\midrule',
    ]
    for d in drugs:
        cm = float(d['cmax_free_nM'])
        c4 = float(d['blinova_c4_nM'])
        rat = c4 / cm
        lines2.append(
            f"{d['drug'].capitalize()} & {d['tdp_class'][:4] if d['tdp_class']=='Intermediate' else d['tdp_class']} & "
            f"{fmt_n(cm)} & {fmt_n(d['cmax_blinova_nM'])} & "
            f"{fmt_n(d['blinova_c1_nM'])} & {fmt_n(d['blinova_c2_nM'])} & {fmt_n(d['blinova_c3_nM'])} & "
            f"{fmt_n(c4)} ({rat:.1f}$\\times$) \\\\"
        )
    lines2 += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    open(os.path.join(OUT_DIR, 'table_s2_concs.tex'), 'w').write('\n'.join(lines2) + '\n')

    # --- Table S3: Split cleanly into S3 (Training-12 + Blind-16 cutpoints, ties, QWK, CMs)
    #               and S4 (All-28 tertile bounds with BOTH LR_High and LR_Low) ---
    labels = {'Kernik_MC': 'Kernik-MC', 'Kernik_gKr': 'Kernik-$g_{\\mathrm{Kr}}$', 'Plain_Margin': 'Plain Margin', 'Bnet_3ch': '$B_{\\mathrm{net}}$ (3-ch)', 'Bnet_4ch': '$B_{\\mathrm{net}}$ (4-ch)'}
    lines3 = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{\textbf{Training-12 and Blind-16 thresholded classification performance, fitted cutpoints, cutpoint tie counts, pairwise binary AUCs (High vs.\ rest / Low vs.\ rest / High vs.\ Low), and full $3\times 3$ confusion matrices at 600\,s steady state.} '
        r'Cutpoints $(c_{\mathrm{lo}}, c_{\mathrm{hi}})$ are the first training-optimal pair fitted solely on the 12 training drugs (rows of $3\times 3$ CM: true Low/Intermediate/High; columns: predicted Low/Intermediate/High). '
        r'Tied opt.\ counts all cutpoint pairs achieving identical training-12 accuracy, and range gives the resulting blind-16 accuracy span across tied training optima.}',
        r'\label{tab:s3_cm_lr}',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{2.6pt}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{@{}llccccccc@{}}',
        r'\toprule',
        r'hERG & Model & Cutpoints $(c_{\mathrm{lo}}, c_{\mathrm{hi}})$ & Ties & Train-12 (QWK) & Blind-16 (range) & QWK & Blind AUCs (H/L/HL) & Blind $3\times 3$ CM (L/I/H rows) \\',
        r'\midrule',
    ]
    for htag in ('WO', 'MAN'):
        for m in ('Bnet_4ch', 'Bnet_3ch', 'Kernik_MC', 'Kernik_gKr', 'Plain_Margin'):
            fo = cls[htag]['fitted_first_opt'][m]
            tf = cls[htag]['threshold_free_blind16'][m]
            c_lo, c_hi = fo['first_cuts']
            cuts_s = f"({c_lo:+.3f}, {c_hi:+.3f})"
            tr_s = f"{fo['train']['acc']}/12 ({fo['train']['qwk']:.2f})"
            vr = fo['valid_acc_range']
            bl_s = f"{fo['valid']['acc']}/16 ({vr[0]}--{vr[1]})"
            aucs_s = f"{tf['high_vs_rest']:.2f}/{tf['low_vs_rest']:.2f}/{tf['high_vs_low']:.2f}"
            cm = fo['valid']['confusion']
            cm_s = f"[{cm[0][0]},{cm[0][1]},{cm[0][2]}] / [{cm[1][0]},{cm[1][1]},{cm[1][2]}] / [{cm[2][0]},{cm[2][1]},{cm[2][2]}]"
            lines3.append(f"{htag} & {labels[m]} & {cuts_s} & {fo['n_tied_train_optima']} & {tr_s} & {bl_s} & {fo['valid']['qwk']:.2f} & {aucs_s} & {cm_s} \\\\")
        if htag == 'WO':
            lines3.append(r'\midrule')
    lines3 += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    open(os.path.join(OUT_DIR, 'table_s3_cm_lr.tex'), 'w').write('\n'.join(lines3) + '\n')

    # --- Table S4: All-28 score-tertile bounds and likelihood ratios (LR_High and LR_Low) ---
    lines4 = [
        r'\begin{table}[htbp]',
        r'\centering',
        r'\caption{\textbf{All-28 score-tertile bounds and diagnostic likelihood ratios ($\mathrm{LR}_{\mathrm{High}}$ and $\mathrm{LR}_{\mathrm{Low}}$, Deeks and Altman, 2004) at 600\,s steady state.} '
        r"All 28 drugs are partitioned into Low ($n=10$), Mid ($n=9$), and High ($n=9$) score tertiles using the reported tertile boundaries $(q_1, q_2)$ on each model's native continuous score scale so readers can combine model outputs with their own priors and decision thresholds.}",
        r'\label{tab:s4_lrs}',
        r'\scriptsize',
        r'\setlength{\tabcolsep}{3.5pt}',
        r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{@{}llcccc@{}}',
        r'\toprule',
        r'hERG & Model & All-28 Tertile Bounds $(q_1, q_2)$ & Low/Mid/High Counts [L,I,H] & All-28 $\mathrm{LR}_{\mathrm{High}}$ (L / M / H) & All-28 $\mathrm{LR}_{\mathrm{Low}}$ (L / M / H) \\',
        r'\midrule',
    ]
    for htag in ('WO', 'MAN'):
        for m in ('Bnet_4ch', 'Bnet_3ch', 'Kernik_MC', 'Kernik_gKr', 'Plain_Margin'):
            lr_d = cls[htag]['likelihood_ratios_all28'][m]
            q1, q2 = lr_d['tertile_bounds']
            b = lr_d['bands']
            cnts = f"{b['Low_band']['counts_LIH']} / {b['Mid_band']['counts_LIH']} / {b['High_band']['counts_LIH']}".replace(' ', '')
            lrh = f"{b['Low_band']['LR_high']:.2f} / {b['Mid_band']['LR_high']:.2f} / {b['High_band']['LR_high']:.2f}"
            lrl = f"{b['Low_band']['LR_low']:.2f} / {b['Mid_band']['LR_low']:.2f} / {b['High_band']['LR_low']:.2f}"
            lines4.append(f"{htag} & {labels[m]} & ({q1:+.3f}, {q2:+.3f}) & {cnts} & {lrh} & {lrl} \\\\")
        if htag == 'WO':
            lines4.append(r'\midrule')
    lines4 += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    open(os.path.join(OUT_DIR, 'table_s4_lrs.tex'), 'w').write('\n'.join(lines4) + '\n')
    print('Wrote tables/table_s1_inputs.tex, table_s2_concs.tex, table_s3_cm_lr.tex, table_s4_lrs.tex')

if __name__ == '__main__':
    main()
