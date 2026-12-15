# Lightweight package examples

Install the repository with `python -m pip install -e .` first. These commands
use the installed package and have no path injection, training or downloads.

```bash
python examples/method_demo.py
python examples/check_certificates.py --output run_outputs/certificates.json
```

The method demo calls the retained finite-knot and stratified PHCM monitors,
the exact global canonical operator, the scoped empirical-panel certificate,
and the fixed-surrogate support selector. Its small constructed input is not
an application benchmark. It shows that missing conditions leave the
certificate inactive; conditions stipulated for the toy latent paths activate
only the corresponding conditional panel calculation.

The fixed checker executes the twelve fixed reference groups and can run without
pytest. Omitting `--output` prints its complete JSON result without writing a
file. The pytest suite calls the same fixed checker, so its case definitions
stay identical. The checks do not estimate statistical coverage.

Use `python -m pip install -e '.[test]'` followed by `python -m pytest` for the
complete lightweight regression suite. Experiment regeneration and figure/table
replay have separate entry points and dependencies described in the repository
README.
