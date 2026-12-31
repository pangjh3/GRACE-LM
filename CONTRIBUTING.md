# Contributing

Use Python 3.11 or newer and install the dependencies in the README. Run `make test` and `make figures` from the repository root. The tests use tiny random models and never fetch external weights.

Please include a small regression test for changes to masking, cache reuse or scoring. For a numerical difference, specify the checkpoint, training and evaluation policies, context length, precision, compiler and seeds. Explain whether the measurements are a new run or a reanalysis of the published summaries.

Keep weights, source text, generated answers, machine paths and access tokens out of commits. Changes to published results should include provenance and a description of the affected comparisons. Preserve existing file licenses.
