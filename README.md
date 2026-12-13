# Data and code: steady-state audit of hiPSC-CM action-potential models on the 28-drug CiPA panel (`v2.0.0`)

This deposit accompanies the manuscript *"Multi-channel iPSC-cardiomyocyte action-potential models do not outperform simple algebraic block scores on the 28-drug CiPA panel: a steady-state, model-structure, and assay-uncertainty audit"* (Daniel Reda, ORCID `0000-0001-6160-6215`).

Archived at OSF: [doi:10.17605/OSF.IO/JV4DZ](https://doi.org/10.17605/OSF.IO/JV4DZ).

## v2.0.0 Steady-State & Multi-Model Audit (`v2_steady_state/`)

- **Pre-pacing convergence:** Extending pre-pacing from 10 s to 600 s changes Fridericia-corrected $\mathrm{APD}_{90c}$ by $>5$ ms in 22/23 beating drugs (up to $+71.9$ ms); all `v2.0.0` analyses integrate 600 s to steady state (with 1200 s verification across Kernik-2019, Paci-2013, and Paci-2020).
- **Audited primary pharmacology:** [`v2_steady_state/audited_28drug_inputs.csv`](v2_steady_state/audited_28drug_inputs.csv) pairs FDA White Oak Milnes (`WO`) and manual patch (`MAN`) primary fits from FDA/CiPA `Model-Validation-2018` (`a0924b5`) and documents why `wendyhERGIC50` is excluded. [`v2_steady_state/provenance_check_v2.py`](v2_steady_state/provenance_check_v2.py) verifies 364 primary-input assertions.
- **Threshold-free blinded evaluation (16-drug split):** Four-channel $B_{\mathrm{net}}$ achieves c-index $0.95$ (95% CI $0.84$--$1.00$), matching Paci-2020 ($0.88$--$0.94$), Paci-2013 ($0.92$), Kernik-2019 ($0.90$--$0.92$), $I_{\mathrm{Kr}}$-only runs ($0.92$--$0.93$), and plain hERG margins ($0.90$; paired $p = 0.16$--$1.00$). Fixed external pacing rescues Paci-2020 $q_{\mathrm{Net}}$ from spontaneous inversion ($0.19 \to 0.93$) without exceeding $B_{\mathrm{net}}$.
- **Continuous readouts & mechanism:** On Blinova et al. (2018) true nanomolar doses and transcribed numeric Lee et al. (2025) Tables S2--S4 (`v2_steady_state/lee_tables_s2_s4.csv`), multi-channel simulation matches $I_{\mathrm{Kr}}$-only rank correlation ($\rho = 0.66$ vs. $0.67$, $p = 0.74$; Lee $0.70$ vs. $0.71$, $p = 0.77$) while recovering calcium-channel blocker shortening.
- **Automated manuscript CI:** Run all five verification layers (`provenance_check_v2.py`, physics invariants, statistical/claim logic, cross-artifact sync, and prose clarity):

```bash
python3 v2_steady_state/run_paper_tests.py
```

### `v2_steady_state/` directory layout

- `audited_28drug_inputs.csv`, `lee_tables_s2_s4.csv`, `primary_fda_cipa/`, `paci_2013_ventricular.cellml`, `paci_2020.mmt`
- Simulation & audit scripts: `day1_core_benchmark.py`, `day2_part1.py`, `day2_part2_fail_pop.py`, `day2_avenues.py`, `hardening_part1_paci2020.py`, `hardening_part2_mc40.py`, `qnet_monotonicity_sweep.py`, `round2_resolution_audit.py`, `unify_bnet_mean.py`
- Results & artifacts: `day1_results/`, `day2_results/`, `figures/`, `tables/`, `validation_crosscheck_rev1.tex`, `validation_crosscheck_rev1.pdf`
- Test runner & suites: `run_paper_tests.py`, `provenance_check_v2.py`, `tests/`

---

## Historical v1.2 Preprint Archive (`cipa_validation/`, `ta1_causal_prototype/`)

The sections below document the original `v1.2.2` (10 s pre-pacing) deposit preserved alongside `v2_steady_state/` for reproducibility.

This deposit accompanies the preprint "A multi-channel iPSC-cardiomyocyte repolarization
model does not beat a hERG-only model on CiPA risk classification". It holds the analysis
code, the derived result files, the drug reference table, and the manuscript source.

Archived at OSF: [doi:10.17605/OSF.IO/JV4DZ](https://doi.org/10.17605/OSF.IO/JV4DZ).

## Result

We tested the Kernik-2019 iPSC-CM model, run with a three-current Hill block, against a
hERG-only model on two endpoints and two measured datasets.

On the three-class CiPA risk label, the hERG-only model wins. On the same 12/16
fit-and-freeze split it scores 18 of 28 drugs on static hERG input and 19 of 28 on dynamic
input. The multi-channel model scores 17 of 28, and 16 of 28 when the free exposure is swept.

On the continuous repolarization readout, the multi-channel model does better. Against
Blinova et al. (2018), with a Fridericia correction on both sides, its Spearman rank
correlation is 0.70 over 112 drug-dose points, against 0.62 for hERG-only. Its direction is
right on 82 of 92 measurable points, against 72 of 92 for hERG-only and for a rule that
always predicts prolongation. Against Lee et al. (2025) it recovers the measured FPDc rank at
0.67 over 75 drug-dose cells, and that figure depends on dose: 0.55 at 1x Cmax, 0.84 at 10x.

So the added channels improve rank and direction, and they do not improve the risk label.
The preprint also reports four negative or null results: the population confidence signal
is overconfident, adding I_Ks has no effect, adding I_NaL lowers accuracy, and the model's
own mechanism recovery fails on most single-current and current-pair tests.

## Contents

- `cipa_validation/` analysis scripts, the 28-drug reference table, and every CSV and JSON
  the scripts produce.
- `ta1_causal_prototype/` the model wrappers and the Kernik-2019 CellML file.
- `preprint/` the manuscript LaTeX source and the figure PDFs.

The layout matches the original working tree, so the scripts run unchanged. Run them from
inside `cipa_validation/`.

Several scripts carry a limitation number, I1 to I7 (for example `i1_mechanism_recovery.py`
and `population_risk.py`, which is I6). Each number marks one known weakness of the model
that we tested before writing the preprint. The numbers appear in docstrings and in some
committed output files, so they are kept.

## Third-party data

The FDA/CiPA inputs in `v2_steady_state/primary_fda_cipa/` and
`cipa_validation/cipa_28drug_reference.csv` are redistributed unmodified under GPL-3.0
(`LICENSE-GPL-3.0`). See `NOTICE` item 5.

Two other inputs are not redistributed and must be obtained from their sources.

1. Blinova et al. (2018) released per-well Excel data. Save it as
   `cipa_validation/source_data/Blinova_etal_2018_data.xlsx` before running
   `blinova_validation.py`, `margin_comparison.py`, or `collapse_calibration.py`.
2. Lee et al. (2025) main text. Save the article PDF as
   `cipa_validation/source_data/1-s2.0-S0006291X2501472X-main.pdf` before running
   `lee_fig3_extract.py`. Figure 3 is a heatmap of per-drug FPDc change, and the analysis
   digitizes it. The supplement tables (uncorrected FPD) are image-only and are not used.

The Kernik-2019 CellML model (`ta1_causal_prototype/kernik_2019.cellml`) comes from the
Physiome Model Repository (exposure e/805) with the Kernik et al. (2019) publication.

## Environment

Python 3 with `numpy`, `scipy`, `openpyxl`, `matplotlib`, `Pillow`, and `myokit` built
with the CVODE (SUNDIALS) backend. The Lee digitization scripts also call `pdftoppm`, from
poppler.

## Reproduce

Run from `cipa_validation/`, in this order, except where a line says otherwise. Later
scripts read files the earlier ones write. Every output is already committed, so any single
script also runs on its own.

```
python cipa_validation_harness.py       # three-class CiPA benchmark (the headline result)
python cipa_validation_harness_iks.py   # I4: add IKs to the block panel
python cipa_validation_harness_inal.py  # add a late-sodium current to the model
python variant_susceptibility.py        # drug margins in healthy and long-QT backgrounds
python vc_additivity_probe.py           # variant x drug additivity probe
python vc_myh7_w3_stress_test.py        # MYH7 conductance projection, imports the probe above
(cd ../ta1_causal_prototype && python worked_example_reads.py doses \
   && for k in 0 1 2 3 4 5 6 7; do python worked_example_reads.py grid $k 8; done \
   && python worked_example_reads.py rank)   # mechanism grid and rankings
python risk_uncertainty.py              # I2: distance of each call from a class boundary
python population_risk.py               # I6: population of models, both modes
python i2_calibration.py                # I2: is the population confidence calibrated?
python population_ranking.py            # mechanism ranking across the population
python i7_continuous_risk.py            # I7: continuous risk across the dose curve
python i1_mechanism_recovery.py         # I1: mechanism recovery self-test
python cmax_sensitivity.py              # free-Cmax sensitivity of the risk calls
python blinova_validation.py            # Blinova rank and direction (uncorrected)
python margin_comparison.py             # multi-channel vs hERG-only margin, three modes
python rate_correction.py               # Fridericia correction, reads margin_comparison_results.csv
python collapse_calibration.py
python lee_fig3_extract.py              # digitize Lee Figure 3 into ordinals
python lee_fig3_verify.py               # independent second read of the same cells
python lee_comparison.py                # rank the model against the Lee panel
python make_preprint_figures.py         # writes figures into preprint/figures
```

`margin_comparison.py` takes about eight minutes (336 Myokit runs). The Blinova and Lee
scripts need the third-party files listed above.

## Key result files

- `cipa_validation/margin_comparison_summary.json` rank and direction, three channel sets.
- `cipa_validation/rate_correction_summary.json` the primary corrected Blinova numbers.
- `cipa_validation/direction_agreement_summary.json` direction agreement and the base rate.
  No script in this repository writes this file. The same counts appear in
  `rate_correction_summary.json`.
- `cipa_validation/cipa_validation_summary.json` the three-class benchmark and the frozen cuts.
- `cipa_validation/margin_comparison_results.csv` per-point APD90, cycle length, and state.

## License

This repository carries three licenses. `NOTICE` states which file falls under which.

| Scope | License | File |
|---|---|---|
| Analysis and figure scripts (`*.py`) | MIT | `LICENSE` |
| Manuscript source and PDF (`preprint/`), derived result files (`*.csv`, `*.json`) | CC BY 4.0 | `LICENSE-CC-BY-4.0` |
| FDA/CiPA inputs: `cipa_validation/cipa_28drug_reference.csv`, `v2_steady_state/primary_fda_cipa/` | upstream GPL-3.0, not relicensed | `LICENSE-GPL-3.0` |
| `ta1_causal_prototype/kernik_2019.cellml` | upstream, not relicensed | Physiome Model Repository e/805 |

The Blinova and Lee inputs are not redistributed. See `cipa_validation/source_data/README.md`.
