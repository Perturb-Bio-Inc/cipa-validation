# Data and code: multi-channel iPSC-CM model versus a hERG-only model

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

## Third-party data are not redistributed

Two inputs are third-party and must be obtained from their sources.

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

This repository carries two licenses. `NOTICE` states which file falls under which.

| Scope | License | File |
|---|---|---|
| Analysis and figure scripts (`*.py`) | MIT | `LICENSE` |
| Manuscript source and PDF (`preprint/`), derived result files (`*.csv`, `*.json`) | CC BY 4.0 | `LICENSE-CC-BY-4.0` |
| IC50 and Hill values in `cipa_validation/cipa_28drug_reference.csv` | upstream, not relicensed | FDA/CiPA reference set, GPL-3.0 |
| `ta1_causal_prototype/kernik_2019.cellml` | upstream, not relicensed | Physiome Model Repository e/805 |

Third-party inputs are not redistributed. See `cipa_validation/source_data/README.md`.
