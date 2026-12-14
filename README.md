# Order, diacritics or length? Code, window sets and results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25169757.svg)](https://doi.org/10.5281/zenodo.25169757)

Code, window sets, per-run results, per-window predictions and figures for the
article "Order, diacritics or length? A controlled evaluation of character-level
models for discriminating closely related languages" by Erik Jose Vera Mercado
and Johann Vera, on closely related languages (Spanish/Portuguese, Czech/Slovak, Danish/Norwegian Bokmål)
in short character windows drawn from Universal Dependencies 2.19. The article is under peer review; its text is not part of this release.

## Contents

| Folder | What it holds |
|---|---|
| `code/` | Window generator, models, experiment drivers, analyses, tables, figures, tests |
| `results/` | Every per-run result as CSV, selected hyperparameters, tuning logs and derived analyses |
| `predictions/` | Per-window test predictions of the runs (`.npz`, no text). The files of `preds_rev` hold the true label, the prediction and the block index of every test window and, in the control, its document; for the official test windows of the control the document field holds the placeholder string `None`. The 54 files of the OpenLID-v3 runs also hold the array `top`, the label that the identifier ranks first among all its labels (for example `ces_Latn`). The 120 first-version files of `preds` hold the true label, the prediction and a confusion matrix but no block index; the analysis takes their block indices from the window generator. Some HMM variants of the table on latent order have no prediction file, only their accuracies in `results/hmm_eps.csv`: the chain-initialised HMM before EM, the continuations of EM to 400 and 600 iterations, and the runs with the emission floor 1e-3 of the 1-, 32- and 128-state and chain-initialised models |
| `windows/` | The window sets of every condition and seed, the windows from other treebanks and the control windows, written by `code/export_windows.py`, with `SHA256SUMS` (CC BY-SA 4.0; the windows from GSD and FicTree are not included, see below). `SHA256SUMS-recreated` lists the SHA-256 sums of the six files that `--with-gsd` and `--with-fictree` recreate, so that recreated windows can be verified. The training rows of the control files carry no document field |
| `hmm_params/` | The parameters of the trained HMMs of every condition (`.npz`), so that they need not be retrained to repeat the evaluations (the Czech and Slovak models retrained in the control are not saved) |
| `figures/` | The figures of the article (PNG) |
| `manuscript/` | The result macros (`results_macros.tex`) and the tables (`table_*.tex`) that `code/lid_revision_report.py` writes; the LaTeX source of the article is not part of this release |
| `shared/` | `download_data.py` and the SHA-256 manifests of the input data |
| `check_numbers.py`, `check_numbers_C.py` | Check of every number in the article against the macros (needs the LaTeX source of the article), and an independent recomputation of the main quantities from the run files and the saved predictions |

## Data and licences

UD 2.19 (http://hdl.handle.net/11234/1-6316), tag `r2.19` of each repository.
Study treebanks: UD_Spanish-AnCora (CC BY 4.0; its README notes a GNU licence
inherited from the original AnCora data), UD_Portuguese-Bosque, UD_Czech-CAC,
UD_Slovak-SNK, UD_Norwegian-Bokmaal (CC BY-SA 4.0) and UD_Danish-DDT (GPL-2.0 or
CC BY-SA 4.0; used under CC BY-SA 4.0). Additional test treebanks: Spanish and
Portuguese PUD (CC BY-SA 3.0), Czech PUD (CC BY-SA 4.0), Spanish GSD and
Portuguese GSD, and Czech FicTree (CC BY-NC-SA 4.0). The two GSD treebanks are
labelled CC BY-SA 4.0, but their READMEs apply that licence to the annotations
and say of the underlying sentences that the provider claims no ownership or
copyright and that they may be protected in some jurisdictions. The windows from
GSD and from FicTree are raw text of these sources; they are used for evaluation
only and are not redistributed (`export_windows.py --with-gsd --with-fictree`
recreates them from your copy of the UD release; the prediction files for them
hold labels and block indices, no text). Only the raw sentence text (`# text`)
is used.

* Window sets and derived results: CC BY-SA 4.0 (ShareAlike of the sources).
* Code: MIT licence (`LICENSE`).
* OpenLID-v3: Hugging Face `HPLT/OpenLID-v3`, revision
  `6b9560483e17e42f48d86cebf22b4b58dffeaa70`, GPL-3.0; not redistributed.

```
python shared/download_data.py <work_dir> ud ud_extra openlid   # treebanks (with checksums) and OpenLID-v3
export CS_WORKDIR=<work_dir>                                    # where data, caches and predictions live
```

## Environment

`requirements.txt` (main environment): Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1,
pandas 3.0.5, scikit-learn 1.9.1, hmmlearn 0.3.3 (used only by the equivalence
test), threadpoolctl 3.7.0, matplotlib 3.11.2 and huggingface-hub 2.7.0 (used only
by `shared/download_data.py`). `requirements-openlid.txt` (separate
environment for the reference identifier): Python 3.11.18, NumPy 1.26.4,
fasttext-wheel 0.9.2, pandas 3.0.6, scikit-learn 1.9.1. All results were computed on a cloud virtual machine with
two virtual CPUs (Intel Xeon, 2.3 GHz) and 8 GB of memory, without a GPU, with
every numerical library limited to one thread.

## Reproducing the results

Run in this order; each script writes to `results/` and the predictions to
`$CS_WORKDIR/.cache/paperC/`. Scripts are run as `python code/<name>.py` from the
package root with `CS_WORKDIR` set.

1. `test_hmm_equivalence.py` – checks the batched Baum-Welch against hmmlearn.
2. `run_main.py` – tuning on the clean 50-character validation windows (seed 0)
   and the first-version runs of the models without latent states. The HMM grid in
   `lid_models.py` is the extended one (2 to 64 states), so this script selects 64
   states; `run_hmm32.py` makes the 32-state runs of the first version
   (`results/results_runs_hmm32.csv`, Appendix table of the HMMs in every condition).
3. `lid_hmm_check.py` – validation accuracy behind the extension of the HMM grid
   from 32 to 64 states.
4. `lid_revision_eval.py` – runs of every model except the HMM: feature-matched
   controls (LR-1, LR-12, MC2), per-condition re-tuning, length control, diacritic
   shift, mixture training, transliteration variant and the other treebanks.
5. `lid_revision_retune2.py` (re-tuning with count rescaling at L = 20 and 100 and
   grid extension at the edges), `lid_revision_shuffle_fix.py` (TF-IDF models on
   shuffled windows with the exact character analyzer), `lid_revision_retune3.py`
   (removes duplicate rows of the tuning log and applies the extension rule to the
   one case that the duplicates had hidden).
6. `JOB=H1|H2|H3|H4|H5|H6 lid_revision_hmm.py` – trains and saves every HMM (the
   jobs can run in parallel). H5 trains the chain-initialised HMMs with exactly 200
   EM iterations for every language; H6 trains the 128-state models. Then
   `lid_hmm_convergence.py` – EM of the 64-state reference models continued to 400
   and 600 iterations.
7. `lid_revision_hmm_eval.py` – emission floor selected on validation data and
   every HMM evaluation.
8. `lid_revision2_control.py` – the Czech/Slovak control: held-out training
   documents and held-out Slovak works (`results/results_runs_control.csv`,
   `results/control_design.json`).
9. `lid_openlid.py` (OpenLID-v3 environment) – the off-the-shelf reference.
10. `lid_data_checks.py`, `lid_split_composition.py`, `lid_timing.py` – data
    description and duplicate check, composition of the official splits, CPU times.
11. `lid_revision_analysis.py` – cluster bootstrap over blocks and over documents,
    Holm adjustment, equivalence tests, error reduction and log-odds, the control
    and the other treebanks on three scales, recall by language, shared test text,
    observed characters, divergences with the within-language baseline.
12. `lid_revision_report.py` and `lid_revision_figures.py` – macros, tables and
    figures. The report script also checks every statement of the article that
    depends on the sign or the interval of a contrast and stops if one is not
    supported. The published figures were drawn with a styling helper of the
    authoring environment; run stand-alone, the figure script uses plain matplotlib
    settings with the same sizes, so fonts and spacing can differ slightly.
13. `export_windows.py windows` – writes the window files and `SHA256SUMS`
    (`--with-gsd` and `--with-fictree` add the GSD and FicTree windows, which are
    not redistributed).
14. `python check_numbers.py . C` – every number in the article against the macros
    and an independent recomputation of the main quantities.

Every number in the article is a LaTeX macro generated by
`lid_revision_report.py` (`manuscript/results_macros.tex`).

To recompute the tables, contrasts and figures without retraining the models of
the article, copy
`predictions/preds` and `predictions/preds_rev` to `$CS_WORKDIR/.cache/paperC/`,
download the treebanks (first command above; the analysis needs the block and
document structure of the treebank files) and run steps 10 to 12 and 14. Of these
steps only `lid_timing.py` fits models: it fits the nine models without latent
states once more, which takes a few seconds, and rewrites `results/timing.csv`
with the CPU times of the machine it runs on; leave it out to keep the times of
the article. To
repeat the HMM evaluations of step 7 as well, copy `hmm_params/` to
`$CS_WORKDIR/.cache/paperC/hmm_params`. The cluster bootstrap uses 20,000
replicates with the generator seed 20261212; the check of the Monte-Carlo error
(`results/mc_error.csv`) repeats it with 30 further generators and adds about two
minutes to `lid_revision_analysis.py` (`LID_MC_G=0` skips it).

## Using the benchmark

Each line of a window file is a JSON object with the split (`train`, `val`,
`test`), the language, the window text, the index of the block of four sentences
from which the window was cut (`block`, counted within the split of the
language) and, where the treebank marks documents, the document of that block
(`doc`). To compare a new model with the results of the article:

* use the three seeds of a condition and report the mean test accuracy over them;
* compute intervals by resampling the test blocks (or documents) with replacement
  within each language, applying the same resampled units to all seeds and to both
  models of a contrast (`code/lid_revision_analysis.py`);
* for Czech and Slovak, report the control windows (`control_held_seed<k>.jsonl`)
  next to the official test windows: the official Slovak test text is Wikipedia
  text, a genre absent from the Slovak training file, and the official Czech test
  windows come from three documents;
* the control has its own training protocol (Sect. 5.7 of the article). The
  held-out documents are part of the official training files, so a model trained
  on the training windows of `len50_seed<k>.jsonl` has seen them and must not be
  scored on the control windows. Train instead on the `train` rows of
  `control_held_seed<k>.jsonl` for Czech and Slovak and on the `train` rows of
  `len50_seed<k>.jsonl` for the other four languages, with the hyperparameters of
  the reference setting, and test that model on the `test` rows of the control
  file and on the official test windows (`test` rows of `len50_seed<k>.jsonl`).
  The files `control_work-<name>_seed<k>.jsonl` hold the Slovak windows of the
  second control in the same way (one prose work held out);
* for Czech and Slovak, report the accuracy over the pair (the mean of the two
  recalls) next to the recall of each language: the recall of one language
  depends on where a model draws the line between the two languages, and models
  with the same accuracy over the pair can differ by several points in the recall
  of each language;
* the windows from other treebanks that this package contains are those of PUD.
  The windows from GSD and FicTree are recreated from the UD release with
  `code/export_windows.py --with-gsd` and `--with-fictree` (see "Data and
  licences"); the generator is deterministic, so the recreated windows are the
  ones evaluated in the article. Their SHA-256 sums are in
  `windows/SHA256SUMS-recreated` (`sha256sum -c` in the folder of the recreated
  files verifies them).

## Result files

| File | Content |
|---|---|
| `results_runs.csv` | First-version runs. Its HMM rows (emission floor 1e-3, not saved models) and its LR-ngram rows on shuffled windows are superseded by `results_runs_revision.csv` and are not used |
| `results_runs_hmm32.csv` | The 32-state HMM runs of the first version |
| `results_runs_revision.csv` | Every run of the revisions. The model `HMM-chain` is superseded by `HMM-chaineq` (same start, 200 EM iterations for every language) and is kept only as a record |
| `results_runs_control.csv`, `control_design.json`, `control_summary.csv`, `control_scales.csv`, `control_error_ratio.csv`, `control_pair.csv`, `control_pair_gains.csv`, `control_pair_docs.csv`, `control_holm_families.csv` | The Czech/Slovak control: recall of each language, gains and error factors, and the same at the level of the pair (mean of the two recalls); the pair-level results with documents as resampling units on the held-out side (20 Czech documents and 126 Slovak texts: a block belongs to the text of its first sentence, so the blocks of the 165 held-out Slovak texts fall under 126 of them; column `p_holm_family`: Holm adjustment within the four changes of the gains from order); and the Holm-adjusted p-values of the four pair-level changes in four families (`pair4`: the four changes, the family of the article; `pair6`, `order12`, `table18`: wider families from the same table). The column `p_holm_family` of `control_pair_gains.csv` and `control_scales.csv` is the adjustment within the four pair-level changes and within the eight language-level changes |
| `xsource_by_language.csv`, `xsource_by_language_errors.csv`, `xsource_summary.csv`, `fictree_by_work.csv` | Other treebanks by language: gains from order on three scales with their change against the in-source windows of the same language, error factors and the share of Czech windows assigned to Slovak (`p_holm_table`: Holm adjustment within the table of the article); one summary per test set (mean change of the five log-odds gains, ratio of the geometric-mean error factors of the two model families, and the shares of windows on which the unigram model is right and the order-aware model wrong, or both are wrong); and the Czech windows of FicTree by work |
| `openlid_v3_runs.csv`, `openlid_v3_open_errors.csv` | OpenLID-v3 |
| `tuning_clean50_val.csv`, `tuning_revision.csv`, `selected_hyperparameters*.json`, `hmm_grid_extension_val.csv`, `hmm_eps.csv`, `hmm_eps_selected.json` | Hyperparameter search |
| `hmm_revision_log.csv`, `hmm_convergence*.csv`, `hmm_transition_spread.csv`, `timing.csv` | HMM training log, EM continuation, use of order by the HMMs, CPU times |
| `bootstrap_contrasts.csv` | Every contrast with intervals, p-values and scales (the column `family` marks the contrasts of the Holm family and the superseded ones) |
| `mc_error.csv` | Monte-Carlo error of two results that lie at a threshold: the bootstrap repeated with 30 further generators of 20,000 replicates (seeds `[20261212, 5, g]`), one row per generator, one for the replicates of the article and one for the 600,000 replicates pooled: the Holm-adjusted p-values of the four pair-level changes of the control within the family of four (columns `p_holm_gen2`, `p_holm_disc2`, `p_holm_gen3`, `p_holm_disc3`: MC1 minus naive Bayes, LR-12 minus LR-1, MC2 minus naive Bayes and LR-123 minus LR-1), and the interval of the change of the log-odds gain of the HMM on the Czech windows of PUD (`hmm_pud_cs_lo`, `hmm_pud_cs_hi`) |
| `xsource_scales.csv`, `xsource_error_ratio.csv`, `recall_by_language.csv`, `seed_overlap.csv`, `vocab_sizes.csv`, `pair_divergence_rev.csv`, `split_composition.csv`, `data_checks.csv` | Derived analyses |
| `summary_revision.csv`, `extra_macros_*.json` | Aggregates behind the tables and macros |

The scripts and result files of the first version that the revisions replaced
(a McNemar analysis, first-version figures and tables) are not part of this
package.

## Model names

| Article | Code | Features |
|---|---|---|
| NB | `NB` | unigram counts, multinomial naive Bayes |
| LR-uni, MLP-uni | `LR-uni`, `MLP-uni` | standardised unigram counts |
| LR-1, LR-12, LR-123 | `LR-uni-tfidf`, `LR-12`, `LR-ngram` | TF-IDF character 1-, 1-2- and 1-3-grams |
| MC1, MC2 | `MC1`, `MC2` | first- and second-order Markov chains |
| HMM | `HMM` | 64 hidden states, emission floor selected on validation data |
| HMM variants | `HMM-1`, `HMM-32`, `HMM-128`, `HMM-chaineq` | 1, 32 and 128 states; one state per symbol, started at the bigram chain |

## Seeds

Window sampling and model initialisation use the seeds 0, 1 and 2; block phases,
shuffling, mixtures and the bootstrap use generators derived from fixed seeds
stated in the code. Selected hyperparameters: `results/selected_hyperparameters.json`
(first version) and `results/selected_hyperparameters_revision.json` (revision).

## How to cite

Please cite the version archived on Zenodo:

> Vera Mercado, E. J., & Vera, J. (2026). *Order, diacritics or length? Code, window sets and results of a controlled evaluation of character-level models for discriminating closely related languages* (Version 1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25169757

```bibtex
@dataset{vera_mercado_2026_25169757,
  author    = {Vera Mercado, Erik Jose and Vera, Johann},
  title     = {{Order, diacritics or length? Code, window sets and results of a controlled evaluation of character-level models for discriminating closely related languages}},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25169757},
  url       = {https://doi.org/10.5281/zenodo.25169757}
}
```

The DOI [10.5281/zenodo.25169756](https://doi.org/10.5281/zenodo.25169756) refers to all versions and always resolves to the latest one. `CITATION.cff` holds the same information for the "Cite this repository" button of GitHub.
