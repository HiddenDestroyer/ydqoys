> 📊 **free trading signals — daily picks** · [daily picks](https://194-242-56-10.sslip.io/m/gh)

# A-Share Neural Alpha Long-Short

A reproducible research implementation of a neural-network alpha model and a constrained long-short equity strategy for China's A-share market.

The project pairs 133 firm-level characteristics from the Jensen, Kelly, and Pedersen (JKP) factor taxonomy with a multi-task neural network. The model learns a cross-sectional ranking score and nine conditional alpha quantiles at the same time. These forecasts are converted into monthly long and short candidates and then into target weights through an equal-weight-anchored, risk-constrained second-order cone program.

**Author:** Junyuan Ding

## Research design

- **Universe:** ordinary A-shares listed in Shanghai or Shenzhen, subject to the strategy's eligibility rules and financial-sector exclusions.
- **Features:** 133 JKP characteristics, transformed into monthly cross-sectional ranks, plus a factor-coverage feature.
- **Model:** a pooled `134 -> 32 -> 16 -> 8` feedforward network with a ranking head and a monotone nine-quantile head (`q10` through `q90`).
- **Training protocol:** monthly reinitialization, a rolling 72-month training window, and a one-month embargo.
- **Candidate selection:** deterministic top and bottom 1% tails of the global model-ranking distribution.
- **Alpha estimate:** a conditional-mean proxy reconstructed from the nine predicted quantiles.
- **Portfolio construction:** equal-weight anchors, bounded constituent tilts, exact long and short budgets, Ledoit-Wolf covariance estimation, and a hard relative-risk constraint solved with Clarabel.
- **Accounting:** monthly target-weight returns with an exogenous linear turnover cost.

The formal definitions, optimization problem, loss functions, timing conventions, and empirical results are documented in [`paper/main.pdf`](paper/main.pdf).

## Repository layout

```text
config/             Factor definitions, verification records, and strategy settings
paper/              Research paper
reports/imagines/   Publication figures used by the paper
reports/data/       Published backtest tables, weights, and validation records
scripts/            Command-line research pipeline
src/ashare_nn/      Data, factor, model, portfolio, and reporting modules
tests/              Unit and contract tests
data/               Local raw and generated datasets; excluded from Git
```

## Data policy

Raw market, accounting, and reference data, along with intermediate panels and model artifacts, are not distributed with this repository. The root `data/` directory remains excluded by `.gitignore`.

Derived backtest outputs in [`reports/data/`](reports/data/) are versioned and published. They include the monthly ledger, target weights, benchmark-aligned series, annual and aggregate performance summaries, input audits, cost contracts, and validation records. These files make the reported results available for inspection, but they do not replace the proprietary or licensed source data needed to rebuild the research pipeline.

## Environment

- Python 3.12 or later
- CPU execution is supported and is the frozen reference configuration
- LaTeX with XeLaTeX is required only to rebuild the paper

Create an isolated environment and install the package with its development dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Research pipeline
The commands below use [`config/final_strategy.yaml`](config/final_strategy.yaml)
unless another configuration is supplied with `--config`.

```bash
# 1. Normalize locally supplied source data
python scripts/prepare_jkp133_data.py

# 2. Build the JKP133 characteristic panel
python scripts/build_jkp133_factors.py

# 3. Construct the market proxy, historical betas, and future alpha labels
python scripts/build_phase3_alpha_labels.py

# 4. Build point-in-time size quintiles used for training weights
python scripts/build_phase6_size_quintiles.py

# 5. Run monthly rolling NN3 estimation and archive raw forecasts
python scripts/run_phase7_rolling_training.py

# 6. Select long and short candidates and construct quantile-based alpha inputs
python scripts/build_final_candidates.py

# 7. Solve monthly portfolios and produce the backtest ledger and figures
python scripts/run_final_strategy.py
```

Each build stage is checkpointed. Use `--overwrite` only when intentionally
rebuilding existing artifacts. The final backtest also supports a frozen-input
workflow: archived forecasts and candidate files are validated and reused
without retraining the model.

To regenerate the five publication figures from existing local report tables:

```bash
python scripts/generate_visual_report.py
```

## Tests

Run the complete test suite from the repository root:

```bash
pytest -q
```

The tests cover factor definitions and manifests, survivor-universe contracts,
alpha-label timing, model outputs and losses, candidate construction, portfolio
constraints, and final-strategy accounting.

## Example output

The figure below is a historical research backtest, not a live or investable
track record.

![Historical backtest against the CSI 300](reports/imagines/02_net_value_vs_csi300.png)

Additional figures are available in [`reports/imagines/`](reports/imagines/).


---

### 📡 Signals & updates

- **free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
- Daily picks, fresh setups. [Open →](https://194-242-56-10.sslip.io/m/gh)
