# Classical, Bayesian, and Learned Decoders for Compressed-Sensing ECG

Code, per-recording results and trained models for the manuscript

> **Classical, Bayesian, and Learned Decoders for Compressed-Sensing ECG: A Record-Wise Benchmark With Clinical Readouts**
> Fatih Gül — Department of Electrical and Electronics Engineering, Department of Biomedical
> Engineering, and Artificial Intelligence and Internet of Things Research Laboratory,
> Recep Tayyip Erdoğan University, Rize, Türkiye
> (ORCID [0000-0001-5072-2122](https://orcid.org/0000-0001-5072-2122)) — *under peer review*

All signals are public recordings: the MIT-BIH Arrhythmia Database (all 44 non-paced
records) and the PTB Diagnostic ECG Database (40 randomly drawn patients), both from
PhysioNet. No synthetic ECG is used and no data were collected from human participants.

## What is compared

Seven decoders receive identical measurements y = Φx of 256-sample windows (360 Hz):
FISTA (wavelet ℓ1), OMP (wavelet), OMP over a dictionary learned per fold, BSBL-EM,
ISTA-Net+, and re-implementations of the decoders of Hua et al. (Entropy 2022) and
Erkoç (CSSP 2026). Classical hyper-parameters are selected on a validation split of the
training recordings of every fold (`protocol_jbhi.py`). Evaluation is record-wise 5-fold
cross-validation, three training seeds per network, paired Wilcoxon tests across
recordings with Holm correction.

## Pipeline

| Step | Script | Output (`results/`) |
|---|---|---|
| windows of the 44 non-paced MIT-BIH records | `prepare_data2.py` | (data/, not versioned) |
| main benchmark, seed 0 (all decoders) and seeds 1–2 (learned decoders) | `run_cv3.py`, `run_phase5.sh` | `cv_final.csv` (= `cv3_metrics.csv` + `cv5_seeds.csv`), `cv3_qrs.csv` |
| morphology readouts on the saved models | `morph_eval.py` | `morph.csv` |
| classical decoders under the tuning protocol | `rerun_classical.py` (+ `protocol_jbhi.py`) | `jbhi_cv_classical.csv`, `jbhi_qrs_classical.csv`, `jbhi_morph_classical.csv`, `jbhi_tuning.csv` |
| BSBL-EM with amplitude normalisation (main table, clinical readouts) | `rerun_bsbl.py` | `jbhi_cv_bsbl.csv`, `jbhi_qrs_bsbl.csv`, `jbhi_morph_bsbl.csv` |
| BSBL-EM scale check (validation PRD against the normalisation target) | `bsbl_scale_check.py` | `bsbl_scale_check.csv` |
| PTB patient selection | `ptb_select.py` | `ptb_selection.csv` |
| cross-database test, ablation, sensing matrices + quantisation | `run_jbhi.py crossdb / ablation / quant` | `jbhi_crossdb.csv`, `jbhi_ablation.csv`, `jbhi_quant.csv` |
| convergence checks | `conv_check.py`, `conv_check2.py`, `conv_bsbl.py` | `convergence.csv`, `convergence_jbhi.csv` |
| receiver-side cost | `complexity_jbhi.py` | `complexity_jbhi.csv` |
| every number, table and figure of the article and supplement | `make_jbhi.py` | `jbhi_significance.csv`, `jbhi_crossdb_sig.csv`, … and the LaTeX tables/figures |

BSBL-EM uses a fixed noise variance of 1e-8 and a fixed pruning threshold. Both
are absolute, so every window is first rescaled to an RMS of 100 and the
reconstruction is scaled back (`classical2.bsbl_bo`, argument `scale_rms`); this
makes the decoder independent of the recording's amplitude units
(`bsbl_scale_check.py`).

Shared code: `cs_common2.py` (folds, sensing matrices, metrics), `classical2.py` and
`classical_gpu.py` (FISTA, OMP, dictionary learning, BSBL-EM), `learned2.py` (ISTA-Net+,
Hua et al., dilated unrolled decoder, training with early stopping), `qrs_eval.py` and
`morph_eval.py` (clinical readouts).

## Reproducing

```bash
python3 -m pip install numpy scipy pandas scikit-learn matplotlib torch pywavelets wfdb
cd code
python3 prepare_data2.py
python3 run_cv3.py && bash run_phase5.sh && python3 morph_eval.py && python3 rerun_classical.py
python3 rerun_bsbl.py && python3 bsbl_scale_check.py
python3 ptb_select.py && python3 run_jbhi.py crossdb && python3 run_jbhi.py ablation && python3 run_jbhi.py quant
python3 conv_check.py && python3 conv_check2.py && python3 conv_bsbl.py && python3 complexity_jbhi.py
python3 make_jbhi.py
```

Seeds are fixed. The trained models evaluated in the article are attached to the
release `jbhi-v1` (`models_jbhi.zip`); with them, `run_jbhi.py` and `make_jbhi.py`
reproduce the reported numbers without retraining.

## License

Code: MIT License. Results and figures: CC BY 4.0.

## Citation

Please cite the manuscript above (reference updated on publication).
