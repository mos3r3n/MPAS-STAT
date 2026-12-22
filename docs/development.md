# Development

## Set up

```bash
pip install -e ".[dev,docs]"
```

## Tests and lint

```bash
PYTHONPATH=src python -m pytest -q tests
python -m pyflakes src tests
```

The suite builds small synthetic MPAS and IODA files, so it needs no real
data. `tests/test_gallery.py` runs every pipeline end to end on the
synthetic data of `tests/synthetic.py` (about three minutes), checks that
every {doc}`gallery` figure is drawn and copies them into `docs/gallery/`;
set `MPAS_STAT_SKIP_GALLERY=1` to skip it in a quick run. `tests/test_examples.py` loads every YAML in `examples/` and
`configs/`, so a renamed option fails the tests until the examples follow.

## Continuous integration

`.github/workflows/tests.yml` runs pyflakes, the test suite and every
command-line entry point on Python 3.10 and 3.13 for every push and pull
request. `.github/workflows/docs.yml` builds this documentation with
warnings treated as errors and, on `main`, publishes it to GitHub Pages
(enable once under Settings → Pages → Source: GitHub Actions).
`.readthedocs.yaml` lets Read the Docs build the same site.

## Documentation

```bash
sphinx-build -W -b html docs docs/_build/html
```

The gallery images are not in the repository; when any is missing, the
build draws them first (`docs/conf.py`, about three minutes). Set
`MPAS_STAT_DOCS_NO_GALLERY=1` to skip that, for a build without figures.

Pages are Markdown (MyST). The API reference is generated from docstrings
(NumPy or Google style, via napoleon); `tests/test_docs.py` fails if a
module or public function has none. The configuration and example pages include the YAML files directly,
so they never go stale.

## Code layout

See {doc}`guide/layout`. In short: `core/` holds statistics, pooling and
I/O shared by every pipeline; `model/`, `obs/` and `radar/` are the
statistics stages; `graphics/` draws the figures; `cli/` has the thin
command-line wrappers.

## Conventions

- Pools are `{kind, w, m1, m2}` (+ optional `cycles`); combine them with
  the functions in `mpas_stat.core.pooling` rather than averaging
  statistics.
- Paired comparisons align experiments by cycle and on a common sample
  (`align_pools`); never compare by array position.
- Missing inputs are reported, not silently skipped; catch only
  `MISSING_DATA_ERRORS` around reads.
- Labels follow the NCAR mpas-jedi-graphics style: `T (K)`, `rms`,
  `rms: % diff. from Control`.
