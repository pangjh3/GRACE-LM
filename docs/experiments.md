# Reproducing the Part I comparisons

Run commands at the repository root after [installation](../README.md#installation). The CPU tests need no model or dataset downloads. A full run requires a CUDA GPU with BF16 support, a C++17 compiler, space for the input shards, and space for model and optimizer checkpoints. The training program uses one GPU per process.

## Inputs

| Input | Role |
|---|---|
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Base weights and tokenizer |
| [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | Four English documents per update |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Four English documents per update and separate retrieval backgrounds |
| [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/) | Natural question templates from the training split |

```bash
python -m grace_lm.data base
python -m grace_lm.data sources
python -m grace_lm.data prepare
```

The first two commands use the network. The second resolves two Parquet shards (about 5 GiB combined) in the Hugging Face cache and links them into `local/raw/`. Keep the cache available until preparation finishes. For offline setup, place the model and tokenizer files in `local/base/` and provide `pdf.parquet`, `web.parquet` and `train-v1.1.json` in `local/raw/`. See [shard revisions and checksums](../configs/sources.json) and the [model revision and training settings](../paper/data/train.json).

Preparation replays [crop coordinates](../configs/coordinates.json). Each pair gives the zero-based Parquet row and token offset. Even sample indices use FinePDFs-Edu and odd indices use FineWeb-Edu. The original allocation filtered repeated documents, origins and crop contents. Replaying the stored order avoids dependence on a fresh shuffle. Preparation checks the SHA-256 digests of the three NumPy arrays, the paired prompts and their metadata before installing the output directory. The NumPy arrays use little-endian uint16.

| Output | Shape | Purpose |
|---|---:|---|
| train.npy | 12,208 × 4,096 | 50,003,968 original tokens |
| val.npy | 32 × 4,096 | Held-out loss |
| test.npy | 128 × 4,096 | A1 suffix perplexity |
| b4096.npy | 650 × 4,096 | Five question families, including calibration |
| items.json | 650 rows | Evidence, alternative answer and candidate coordinates |

## Train the four continuations

```bash
make native
for policy in dense static random rotate
do
  python -m grace_lm.train --policy "$policy" --out "runs/$policy"
done
```

The loop runs sequentially. Each policy starts from the same Base revision. To check the training path on one GPU before a full run, use a separate run directory.

```bash
python -m grace_lm.train --policy rotate --out runs/pilot --stop-after 1
python -m grace_lm.train --policy rotate --out runs/pilot --resume
```

The second command continues to update 1,526. A checkpoint records the last complete saved update, the parameters, the optimizer state and the sampling configuration. The scheduler is deterministic in the absolute update number. Progress is saved every 100 updates, at an explicit stop and at the end. Resume a run with the same compiler, hardware, inputs and policy. A restarted process can append log entries for updates after the last checkpoint, so use update numbers when reading the log.

All runs optimize the 4,095 next-token targets of each document. The prefix is causal and dense through position 511. The local window starts at position 512 and includes the query itself. Each sparse layer and KV head reads 128 remote positions in training. AdamW uses a peak learning rate of 0.00002, betas (0.9, 0.95), weight decay 0.1 and a gradient norm cap of 1.0. The rate warms up for 3% of updates and follows a cosine to 10% of its peak. Eight single-document microbatches form one update. Activations use BF16 autocast and parameters use FP32.

Completed checkpoints are saved in `runs/<policy>/final/`. They include standard Transformers weights, tokenizer files and `access.json`. Use the GRACE-LM decoder to apply a sparse policy. Loading the backbone alone uses its ordinary dense attention.

## Evaluate the five checkpoints

The training label selects the weights. The evaluation label independently selects which positions each query sees. The following example compares the same weights with and without remote access.

```bash
python -m grace_lm.evaluate runs/rotate/final --task a1 --policy recent --out runs/a1-recent.json
python -m grace_lm.evaluate runs/rotate/final --task a1 --policy rotate --budget 32 --out runs/a1-rotate.json
python -m grace_lm.compare runs/a1-rotate.json runs/a1-recent.json
python -m grace_lm.evaluate runs/rotate/final --task retrieval --policy rotate --budget 32 --out runs/b-rotate.json
```

Use `--limit 1` for a pilot on one document or one pair per family. For the full 4,096-token matrices, follow [the matrix script](../scripts/matrix.sh). It skips completed results from the same checkpoint after validating their metadata. All new scores are written under `runs/`. Use a separate output path when varying a setting.

- **A1** scores the final 512 targets. We exponentiate mean NLL across documents after averaging mask seeds within each document.
- **Retrieval** uses the two families selected in the original calibration, single facts and natural questions. Each contributes 100 held-out pairs. The other three families and calibration examples stay out of the headline metrics. Both evidence-bearing versions use identical candidates, which never appear as an option list in the prompt. Top ties receive half credit. The control replaces the evidence with unrelated text of equal length.
- **Exact Match** compares the lowercased word sequences of the first output line and the one-token reference. The greedy decoder stops at a newline, EOS or 16 tokens. We report EM only for dense, recent and RotateKV-32. A longer answer can fail this test despite containing the target word.
- **Units** in new JSON summaries are fractions for accuracy and EM, nats per token for NLL, and ordinary perplexity for PPL. The comparison tool reports left minus right, in percentage points or nats per token. It resamples whole questions within families or whole documents, with 5,000 bootstrap draws. The three sparse mask seeds are repeats on the same units.

## Coverage diagnostic

```bash
python -m grace_lm.coverage --groups 4
python -m grace_lm.coverage --groups 4 --model runs/rotate/final
```

The first command computes the two left panels of Figure 8 from [80 answer coordinates](../configs/answer_positions.json). The second also scores answers on the original prompts. The first 4,079 positions have fixed encodings. The masks vary only over the final 17 question positions. The pool contains 4,016 eligible positions. The CLI counts question positions starting at one. The corresponding column T in D2.csv starts at zero.

## Reproduction boundaries

This release contains a portable implementation of the central comparisons. It uses PyTorch SDPA with a full visibility mask. The published execution used optimized kernels for evaluation. The reference training loop builds masks synchronously. The Python sampler is for inspecting the distribution. Use the native sampler for experiments. Its exact random stream can depend on the C++ standard library. CUDA kernels, arithmetic and library versions can change a trained checkpoint or a tie between candidates. Reported results come from one run per training policy.

The package includes the published aggregate results and plotting code for the longer A2 texts, the direct evidence masking diagnostic and the five general benchmarks. Their raw-data runners are outside this release. The tested CPU path uses Python 3.12, PyTorch 2.15, Transformers 5.0 and NumPy 2.5. The original data replay used Tokenizers 0.23.2. A full GPU retraining is separate from the offline checks.
