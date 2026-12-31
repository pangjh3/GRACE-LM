# Licensing and provenance

The [MIT license](LICENSE) covers the newly written GRACE-LM reference code in this repository. File-specific licenses take precedence.

## Adapted files

The two files marked SPDX-License-Identifier Apache-2.0 retain the [Apache License, Version 2.0](LICENSE-APACHE-2.0). The original license text and copyright notice are preserved. These files were adapted from research extensions developed in a working tree based on [Random Attention](https://github.com/SalesforceAIResearch/Random-Attention).

- `grace_lm/schedule.cpp` combines position-only cyclic, random and fixed-subset sampling in a single entry point.
- `grace_lm/questions.py` factors the question generator and paired prompt construction into functions that take explicit inputs.

The upstream authors are not responsible for the GRACE-LM experiments.

## Research materials

The MIT grant applies only to the new code. The report, its source and graphics, the experiment summaries, and data manifests are separate research materials. Cite the report using [CITATION.cff](CITATION.cff).

No pretrained weights, continued checkpoints, third-party text corpora or per-example predictions are distributed. The setup commands obtain external files from the original providers. Their respective terms apply. See [data sources](docs/experiments.md#inputs).
