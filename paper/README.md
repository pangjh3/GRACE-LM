# GRACE-LM · Part I

**G**enerating with **R**estricted **A**ccess to **C**ontext at **E**ach Step

**Learning to Read a Sparse KV Cache**

*Language Modeling and Fact Retrieval after Continued Pretraining*

This package reproduces the report and its graphics from aggregate experimental results. It contains no weights, document text, question instances or per-example predictions. Re-estimating uncertainty from individual trials or retraining requires the original research environment.

## Build the paper

Use a full TeX Live installation with XeLaTeX, Biber and latexmk. The reference environment uses TeX Live 2024 with Source Serif Pro, Source Sans Pro, TeX Gyre Pagella Math, Fandol and Harano Aji. The fonts load from the TeX tree. Run these commands in the directory containing main.tex.

```sh
python3 charts.py
latexmk -xelatex -halt-on-error -interaction=nonstopmode main.tex
```

The first command needs Python 3.9+ with only the standard library. It regenerates the quantitative panels and four table bodies and checks consistency of the main paired contrasts. The generated files are included, so the second command can run alone. The output is main.pdf. With Make installed, use `make figures` followed by `make`.

## Edit the report

- `naming.tex` defines the family name, its expansion, checkpoint names and short title. The family is GRACE-LM-135M. Two separate macros label the Random and Rotate checkpoints by their training policies. Recheck layout after editing long names.
- `main.tex` contains the cover, English abstract and bibliography style. `body.tex` contains the nine numbered sections. `back.tex` includes the reproduction notes, `abstract-zh.tex`, references and research disclosures.
- `pjh.sty` defines the original page layout, vector mark, color palette, typography, tables and captions. `refs.bib` supplies the numerical citations.
- `figs/lineage.tex`, `masks.tex`, `pair.tex`, `path.tex` and `groups.tex` are hand-authored TikZ diagrams or wrappers. The remaining files in figs are written by `charts.py`. Edit that script for changes to plots or computed tables.

## Reading the data

The supplement uses Rotate-CPT or cyclic for GRACE-LM-Rotate and Random-CPT or random for GRACE-LM-Random. These names identify the training policy. The remaining keys base, dense and static correspond to Base, Dense-CPT and Static-CPT.

The evaluation policy is a separate variable. In policy columns, random denotes RandomKV and rotate denotes RotateKV (cyclic sampling). A budget counts remote positions per layer and KV head at each query. Either checkpoint can run with either policy.

| File under data | Purpose and units |
|---|---|
| train.json | Base model revision and weight digest, data mixture, optimizer and attention settings for GRACE-LM-Rotate. The other continued pretraining runs use the same crops and optimizer settings with the policies in Table 1. |
| matched.csv | Matched Recent, reference and sparse runs. Read rows with subset=calibrated for the primary four-choice question set. acc, pair, absent and em are fractions. em_gain_pp compares free generation against Recent in percentage points. nll_saved is Recent loss minus the row loss in nats per token. |
| AB_D1.csv | Main and subgroup scores before adding Recent. Use sample=main for complete comparisons. acc and coverage are fractions. all_acc pools the five families. |
| generation.json | Recount from 25 saved result files. Counts and file digests by checkpoint, policy and draw. The dense budget 0 is an internal sentinel for full attention. Recent has zero remote reads. |
| paired.csv | Cyclic 32 minus another condition. NLL is in nats per token. acc_pp is in percentage points. A suffix -CPT indicates a checkpoint change. base-CPT is the internal label for the starting model. |
| contrasts.json | Matched differences, percentile intervals and adjusted test results. Positive absolute values favor the cyclic checkpoint. The A1 sign convention is the reverse of paired.csv. The interaction compares random-to-cyclic improvements across training policies. |
| H1.csv | Direct evidence masked after encoding, two choices. Accuracy is in percent. indirect_gain and its bounds are in percentage points. |
| D2.csv | Fixed 4,096-token prompts. The last 17 positions form the question. The number of question positions with remote access in Figure 8 equals the T column plus one. G is the number of independent groups. Accuracy, coverage and hit rate are fractions. |
| D0.csv and controlled.json | Ancillary short, two-choice coverage control on 600 items. Keep these separate from the 80-pair final-query test. |
| benchmark.json | Five selected tasks and six reported checkpoint–policy combinations. s32 uses a 32-token prefix, a 32-token local window and 32 cyclic remote slots. Scores are percentages. The first exposure value is a fraction of items. |
| benchmark-controls.json | Two additional training arms for Table 5 drawn from the completed random and static control summaries. Scores are percentages. The paired difference fields are in percentage points. All s32 rows use RotateKV at inference. |

The two control summaries share the benchmark run's plan digest. The generator checks their reported differences against the benchmark scores for the three original arms. These are existing evaluations of different training policies under a common mask.

The included summaries are sufficient to rebuild all eight figures and six tables. No access to training infrastructure is required.

## Reproducing Table 4 and the cover

The 200 held-out question pairs comprise 100 single facts and 100 natural questions. Each item contributes its two evidence-bearing versions. The equal-length replacement is used for the separate evidence control. The four candidates are absent from the prompt. Ranking awards half credit for a top tie. All five checkpoints use the same vocabulary filter for greedy decoding. It stops at the first newline, EOS (ID 0) or 16 tokens. We compare the first decoded line with the decoded one-token target after lowercasing and joining Unicode word runs with single spaces. This criterion can reject a semantically correct longer response.

Dense and Recent each give 400 scored versions per checkpoint. Recent can reuse an identical prediction across versions with identical reachable inputs. RotateKV-32 contributes 400 versions for each of three mask seeds. Averaging those three scores within each prompt gives equal weight to each of the same 200 pairs. There are 10,000 scored records in total. Each both_exact count requires both versions of the same pair to match under the same seed. The test has no saved free-generation scores for RandomKV inference. A blank value in an EM column means unavailable.

The table generator recomputes EM and ranking from the counts in generation.json and checks all three policies against matched.csv. Dense and RotateKV-32 are also checked against AB_D1.csv. The intervals for changes in EM are the paired, within-family bootstrap estimates in matched.csv. These are descriptive comparisons for one checkpoint per training condition. The included aggregates suffice for the figures and tables.
