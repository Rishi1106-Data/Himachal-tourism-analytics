# Contributing to Himachal Tourism Analytics

Thanks for your interest in this project. It began as an academic
dissertation notebook and has been restructured into a reusable analytics
package; contributions that improve reproducibility, code quality, or
extend the analysis are welcome.

## Ways to contribute

- **Bug reports.** Open an issue describing the problem, the command you
  ran, and the full traceback.
- **Feature proposals.** Open an issue first for anything non-trivial
  (e.g. a new model, a new data source) so the approach can be discussed
  before you invest time in a PR.
- **Documentation.** Fixes to the README, docstrings, or `docs/` are
  always appreciated.

## Development setup

```bash
git clone https://github.com/<your-username>/himachal-tourism-analytics.git
cd himachal-tourism-analytics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Reproduce every processed artefact and figure from the raw data:

```bash
python -m src.pipeline
```

Launch the exploratory notebook:

```bash
jupyter notebook notebooks/Himachal_Tourism_Analysis.ipynb
```

## Code style

- Follow **PEP 8**. Prefer clear, descriptive names over abbreviations.
- Put reusable logic in `src/`, not in notebook cells — the notebook
  should read like a report (narration, figures, and results), not a
  script.
- Every public function should have a docstring stating its purpose,
  not just its parameters.
- Keep functions small and single-purpose; if a function is doing three
  things, it's probably three functions.
- Run a formatter before committing:

  ```bash
  pip install black flake8
  black src/
  flake8 src/
  ```

## Pull requests

1. Fork the repo and create a feature branch: `git checkout -b feat/short-description`.
2. Make your changes with clear, atomic commits (`fix:`, `feat:`, `docs:`, `refactor:` prefixes are appreciated but not required).
3. If you changed analysis logic, re-run `python -m src.pipeline` and confirm the outputs in `data/processed/` and `images/` still make sense.
4. Open a PR describing **what** changed and **why**. Link any related issue.

## Reporting issues responsibly

This project analyses a structured, IoT-checkpoint-style dataset used as a
stand-in for real tourist-vehicle telemetry (see `data/data_dictionary.md`
for the provenance note). If you spot anything in the code or docs that
could be misread as a claim about real, currently operating government
infrastructure, please flag it — accuracy and honest framing matter more
here than impressive-sounding claims.

## Code of conduct

Be respectful and constructive. Disagreements about technical approach are
fine and expected; personal attacks are not.
