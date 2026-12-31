# Licensing and provenance

Copyright (c) 2026 Jianhui Pang

The GRACE-LM code, including the adapted files below, is licensed under the [Apache License, Version 2.0](LICENSE).

## Adapted files

The following files were adapted from research extensions developed in a working tree based on [Random Attention](https://github.com/SalesforceAIResearch/Random-Attention). We retain the upstream notice below and the full [Apache-2.0 license text](LICENSE).

```text
Apache License Version 2.0

Copyright (c) 2026 Salesforce, Inc.
All rights reserved.
```

- `grace_lm/schedule.cpp` combines position-only cyclic, random and fixed-subset sampling in a single entry point.
- `grace_lm/questions.py` factors the question generator and paired prompt construction into functions that take explicit inputs.

The upstream authors are not responsible for the GRACE-LM experiments.

## Research materials

The [Part I technical report](paper/GRACE-LM-Part-I.pdf), *GRACE-LM: Learning to Read a Sparse KV Cache*, is copyright © 2026 Jianhui Pang and licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See [CITATION.cff](CITATION.cff) for citation details.

The code license does not cover standalone illustrations, experimental results or data manifests. Third-party materials remain subject to their own terms.

No pretrained weights, continued checkpoints, third-party text corpora or per-example predictions are distributed. The setup commands obtain external files from the original providers. Their respective terms apply. See [data sources](docs/experiments.md#inputs).
