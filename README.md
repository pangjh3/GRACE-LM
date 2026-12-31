# GRACE-LM

**G**enerating with **R**estricted **A**ccess to **C**ontext at **E**ach Step

[Technical report · PDF](paper/GRACE-LM-Part-I.pdf) · [Experiments](docs/experiments.md) · [中文](README.zh-CN.md)

What can a language model learn when each query sees only a small part of the past? GRACE-LM studies **temporal sparse attention**. Each KV head reads a recent window and a fixed number of older positions. A position skipped by one query remains available to later queries.

![Three policies with equal remote access budgets. Over four queries Static visits three distinct positions, RandomKV nine in this example, and RotateKV twelve.](assets/access.svg)

Each row is a query. **RandomKV** samples a fresh subset at each query. **RotateKV** draws without replacement within a cycle. The static control reuses the initial subset. The illustration holds the pool fixed. During decoding, positions leaving the recent window join the remote pool.

GRACE-LM builds on the question explored in [AnLLM](https://aclanthology.org/2024.findings-acl.295/) of how to train a model for restricted access. Here, ordinary token positions can supply distant context.

**Collaboration**

I welcome research collaborations on sparse attention, long-context language modeling and fact retrieval. Please contact me at [nlp2ct.pangjh3@gmail.com](mailto:nlp2ct.pangjh3@gmail.com).

## Results

We continued pretraining SmolLM2-135M on the same **50,003,968 tokens** under four policies. Rows specify the checkpoint. The PPL columns use two different inference policies, each with 32 remote reads per KV head. Both retrieval columns use RotateKV with 32 reads.

| Checkpoint | RandomKV PPL ↓ | RotateKV PPL ↓ | Four-choice ↑ | Greedy EM ↑ |
|---|---:|---:|---:|---:|
| Base | 123.190 | 122.001 | 29.96% | 0.00% |
| Dense-CPT | 124.866 | 123.403 | 30.00% | 0.00% |
| Static-CPT | 21.598 | 21.582 | 31.50% | 1.17% |
| GRACE-LM-Random | 20.547 | 20.519 | 31.25% | 1.42% |
| GRACE-LM-Rotate | 20.555 | 20.526 | 31.25% | 1.50% |

**Prediction transfers across sampling policies.** The two dynamic checkpoints span 20.519–20.555 PPL on the final 512 targets of 128 held-out 4,096-token documents. For comparison, Base with dense access scores 12.720.

**Fact retrieval remains difficult.** Each of 200 questions has two versions that differ in one fact. With only recent context, both dynamic checkpoints reach 1.75% normalized Exact Match. Adding 32 cyclic reads gives no clear improvement. The ranking and generation scores use the same prompts. Three mask seeds repeat the 400 prompts, yielding 1,200 scored responses per checkpoint.

See [Table 2](paper/GRACE-LM-Part-I.pdf#page=5) for perplexity and [Table 4](paper/GRACE-LM-Part-I.pdf#page=7) for retrieval. Each training condition has one run. These experiments measure attention access and model quality. The reference implementation retains the full KV history and makes no throughput or storage claim.

## Quick start

### Installation

Use Python 3.11+ and a C++17 compiler on Linux or macOS. Run the following from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make native
python -m pytest -q
```

Inspect the sampling rules and replay the coverage diagnostic without model weights.

```bash
python -m grace_lm.schedule
python -m grace_lm.coverage --groups 4
```

The second command uses the recorded answer positions of 80 question pairs. With remote reads enabled at all 17 question positions, RotateKV covers 44.14% of the pool and visits the answer in 45.00% of cases. RandomKV reaches 41.96% and 33.75%, respectively. [Figure 8](paper/GRACE-LM-Part-I.pdf#page=9) shows how these observations compare with accuracy.

### Generate with a local checkpoint

```bash
python -m grace_lm.data base
python -m grace_lm.demo local/base \
  "The capital of Germany is Berlin. The capital of France is" \
  --policy rotate --prefix 8 --window 8 --budget 6 --tokens 2 \
  --native build/schedule.so
```

This short example downloads **Base** and uses smaller windows so the prompt actually exercises sparse access. The report uses a dense prefix of 512 and a local window of 64. Replace `local/base` with a trained checkpoint to evaluate adaptation.

## Train and evaluate

The [experiment guide](docs/experiments.md) covers pinned inputs, the four continuation runs, resuming, paired evaluation and uncertainty estimates. The following commands prepare the shared data, train one checkpoint and evaluate its transfer to RandomKV. The training command starts a full GPU run.

```bash
python -m grace_lm.data sources
python -m grace_lm.data prepare
python -m grace_lm.train --policy rotate --out runs/rotate
python -m grace_lm.evaluate runs/rotate/final --task a1 \
  --policy random --budget 32 --out runs/rotate-on-random.json
```

This release includes reference code for training, cached decoding, the main 4,096-token document and retrieval tests, and the fixed-prompt coverage diagnostic. The [technical report](paper/GRACE-LM-Part-I.pdf) also covers longer texts, evidence masking and general benchmarks. No model weights or raw corpora are bundled.

## Repository guide

| Path | Contents |
|---|---|
| [grace_lm/](grace_lm/) | Python and C++ schedules, decoder, data preparation, training and metrics |
| [configs/](configs/) | Training settings, corpus revisions, row and crop coordinates, input checksums |
| [scripts/matrix.sh](scripts/matrix.sh) | Full five-checkpoint comparison for Tables 2 and 4 |
| [Part I report](paper/GRACE-LM-Part-I.pdf) | Learning to Read a Sparse KV Cache (PDF) |
| [tests/](tests/) | Offline checks for masks, gradients, resumption, cached decoding and scoring |

## Citation

```bibtex
@techreport{pang2026gracelm,
  author = {Jianhui Pang},
  title = {{GRACE-LM}: Learning to Read a Sparse {KV} Cache},
  institution = {PJH Research Reports},
  year = {2026},
  month = dec,
  note = {Part I. Language Modeling and Fact Retrieval after Continued Pretraining}
}
```

## Licenses

- The GRACE-LM code is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE.md) for attribution and details of the adapted files.
- The [Part I technical report](paper/GRACE-LM-Part-I.pdf) by Jianhui Pang is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
