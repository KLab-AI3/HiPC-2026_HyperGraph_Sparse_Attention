# Contributing

Start with a small fixed layout that exhibits the issue. Include a test against the masked dense reference when changing any task boundary, fusion rule or reduction operator.

Install development dependencies with `python -m pip install -e ".[dev,plots]"`. Use `python -m pytest -m "not cuda"` for the CPU suite and `python -m pytest -m cuda` on a supported GPU. Run `ruff format src benchmarks examples tests` before submitting a formatting change.

When changing a kernel or the meaning of a shape, bump the profile schema and rebuild local profiles. Keep operator timings separate from end-to-end measurements. Include the hardware, driver, dependency versions, warmups, repetitions, and the command used for any performance claim.

Exclude datasets, trained weights, device-specific caches and private paths from commits. Use the repository issue tracker for reproducible questions and the paper's contact addresses for private correspondence.
