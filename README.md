# Trading AI Engineering

Building an AI-powered trading system from market data to models, evaluation, risk, and execution — one reproducible engineering step at a time.

This repository accompanies the **Trading AI Engineering** YouTube series.

## Watch → run → inspect

Each stage has the same learning order:

```text
watch the episode
      ↓
run the smallest example
      ↓
inspect the full engineering implementation
```

| Episode | Stage | Video | Smallest example | Full implementation |
|---|---|---|---|---|
| 001 | System map | [Watch](https://www.youtube.com/watch?v=YRGF0TWYnFo) | `docs/architecture.md` | repository architecture |
| 002 | Data pipeline | [Watch](https://youtu.be/kltuqw7vKrY) | `examples/ep002_mt5_minimal.py` | `experiments/ep002_market_data/` |
| 003 | Target | [Watch](https://youtu.be/VfnH1q76fj4) | `examples/ep003_target_minimal.py` | `experiments/ep003_forecast_horizon/` |
| 004 | Feature set | [Watch](https://youtu.be/SNOTNSZoNQY) | `examples/ep004_feature_set_minimal.py` | `experiments/ep004_feature_engineering/` |
| 005 | Bitcoin H1 baseline | [Watch](https://www.youtube.com/watch?v=iEr_WGBUkxQ) | `examples/ep005_baseline_minimal.py` (teaching example) | [BTC H1/H4/D1 run guide](https://github.com/EAPrognoz/Trading-AI-Engineering/blob/release/btc-mtf-foundation-20261002/experiments/ep005_baselines/README.md) |
| 006 | Bitcoin baseline stability | [Watch](https://www.youtube.com/watch?v=rxJymSciu7A) · [CodeLab](https://www.youtube.com/watch?v=IDaKQQjM79k) | [CodeLab audit notebook](https://github.com/EAPrognoz/Trading-AI-Engineering/blob/release/ep006-btc-stability-20261003/experiments/ep006_baselines/EP006_Bitcoin_Baseline_Stability_CodeLab.ipynb) (requires a saved run) | [experiments/ep006_baselines/](https://github.com/EAPrognoz/Trading-AI-Engineering/tree/release/ep006-btc-stability-20261003/experiments/ep006_baselines) |
| 007 | Three forecast questions | [Watch](https://youtu.be/6me2vpiVD4M) | [Audit the saved ECB run](https://github.com/EAPrognoz/Trading-AI-Engineering/blob/release/ep007-three-forecast-questions-20261009/experiments/ep008_joint_five_observation_predictability/audit_saved.py) | [Experiment, results, and reproduction guide](https://github.com/EAPrognoz/Trading-AI-Engineering/blob/release/ep007-three-forecast-questions-20261009/experiments/ep008_joint_five_observation_predictability/README.md) |

Episode 005's published Bitcoin H1/H4/D1 benchmark is on the
`release/btc-mtf-foundation-20261002` branch. Follow its
[BTC run guide](https://github.com/EAPrognoz/Trading-AI-Engineering/blob/release/btc-mtf-foundation-20261002/experiments/ep005_baselines/README.md) with your own authorized broker data.
The minimal B0 example on `main` is a teaching example, not a reproduction of
that measured benchmark.

Episode 006 code is on the `release/ep006-btc-stability-20261003` branch.
Follow its [run guide](https://github.com/EAPrognoz/Trading-AI-Engineering/blob/release/ep006-btc-stability-20261003/experiments/ep006_baselines/README.md)
to prepare your own local data and private config; the CodeLab notebook audits saved outputs.

Episode 007's public ECB experiment is on the
`release/ep007-three-forecast-questions-20261009` branch. Its
[saved-run audit](https://github.com/EAPrognoz/Trading-AI-Engineering/blob/release/ep007-three-forecast-questions-20261009/experiments/ep008_joint_five_observation_predictability/audit_saved.py) checks the published snapshot and predictions
without fitting models. The internal `ep008_joint_five_observation_predictability`
folder name is retained; it belongs to the published Episode 007.

See [docs/series-map.md](docs/series-map.md) for the video-to-code map.

## Code Labs

The following index covers the eleven downloadable practice ZIPs in `code_labs/` on `main`. Other series resources are linked from the episode table and [series map](docs/series-map.md).

| Lab video | Parent episode | Practice ZIP | What the lab verifies |
|---|---|---|---|
| [Architecture Code Lab](https://youtu.be/gmFeKmQhPzE) | [System map](https://youtu.be/YRGF0TWYnFo) | [Download practice](code_labs/architecture/Architecture_Code_Lab_Practice_v1.zip) | Audit six actual SHA-256 references and the documented feature order, scaler partition, and chronological boundaries in an archived research run. |
| [Stronger Forex Forecast Code Lab](https://youtu.be/qiikYH3FK6I) | [Stronger Forex Forecast](https://youtu.be/T5FMA9OlYaE) | [Download practice](code_labs/stronger_forex_forecast/Stronger_Forex_Code_Lab_practice_v1.zip) | Check saved EURUSD H1 forecast-report completeness across 6,163 forecast points; reject a deliberately incomplete report. |
| [Numeric Parity Code Lab](https://youtu.be/ENkVFpLJA_o) | [Numeric Parity](https://youtu.be/FRMNfem-bYw) | [Download practice](code_labs/numeric_parity/Numeric_Parity_Code_Lab_practice_v1.zip) | Audit the saved numerical-parity evidence. |
| [MSE vs MAE Code Lab](https://youtu.be/rJYteq1zMWs) | [MSE vs MAE](https://youtu.be/pa5q8Jl0U74) | [Download practice](code_labs/mse_mae/MSE_MAE_Code_Lab_practice_v1.zip) | Recompute saved aggregate error comparisons and reject a mismatched origin count. |
| [5-Step FX Code Lab](https://youtu.be/pouZAEmBhHs) | [5-Step FX Forecast](https://youtu.be/A9DG4A3vdBo) | [Download practice](code_labs/five_step_fx/Five_Step_FX_Code_Lab_Practice.zip) | Audit saved endpoint and full-path forecast scores; reject a missing intermediate horizon. |
| [Feature-Axis CNN Code Lab](https://youtu.be/r330JjlAEJY) | [Feature-Axis CNN](https://youtu.be/Xt8el4ygZTk) | [Download practice](code_labs/feature_axis_cnn/Feature_Axis_CNN_Code_Lab_Practice_v1.zip) | Check known-input tensor values and feature order before inference; shape alone is insufficient. |
| [NNL Final Test Code Lab](https://youtu.be/hMMt2MunVh4) | [Watch a Neural Network Learn](https://youtu.be/U6UDjNMf2Pc) | [Download practice](code_labs/nnl_final_test/NNL_Final_Test_Code_Lab_Practice_v1.zip) | Audit 64 saved predictions and independently recalculate their MSE. |
| [MLP Checkpoint Audit](https://youtu.be/6ZgmccMJvwE) | [Bigger Neural Network](https://youtu.be/CCjrwdGoBvE) | [Download practice](code_labs/mlp_checkpoint/MLP_Checkpoint_Code_Lab_Practice_v1.zip) | Reproduce the saved earliest-minimum projected validation MAE selection across nine historical runs. |
| [Decision Trees Frozen Rule Code Lab](https://youtu.be/p3IaX-IjLOs) | [Decision Trees](https://youtu.be/KQuNs7M0TfQ) | [Download practice](code_labs/decision_trees/Decision_Trees_Frozen_Rule_Code_Lab_Practice_v1.zip) | Check equality and the next representable float32, including a deliberately wrong feature order. |
| [Graph Models Causal Edges Code Lab](https://youtu.be/wALx20y_AbE) | [Graph Models](https://youtu.be/O-1nC9AmfUo) | [Download practice](code_labs/graph_models/Graph_Models_Causal_Edges_Code_Lab_Practice_v1.zip) | Check causal topology and predecessor means on a synthetic five-node fixture; reject reversed, duplicate and missing edges. |
| [Temporal CNN Time-Axis Code Lab](https://youtu.be/XVFe3xRihbo) | [Temporal CNN](https://youtu.be/3HHmuT5vCSI) | [Download practice](code_labs/temporal_cnn/Temporal_CNN_Time_Axis_Code_Lab_Practice_v1.zip) | Check known interior values, receptive field and rejection of a future impulse; reject intentional reshape and right-padding mutants. |

Requirements vary by lab; follow the README inside each ZIP. Nine packs use only the Python standard library. Feature-Axis CNN requires Python 3.11+ with NumPy and pandas; Temporal CNN requires Python 3.11+ with CPU PyTorch. These exercises use limited research artifacts and targeted audits. They do not perform new training, independent held-out evaluation, or profitability testing. The architecture checks the documented chain, not unprovided upstream inputs; the decision-tree test checks a known synthetic fixture against a frozen rule. The feature-axis CNN exercise checks a known-input fixture, not arbitrary stale labels or new market inference.

## Read-only data audits

The [MT5 deal cost report](experiments/mt5_cost_report_r1/public/README.md)
preserves profit, commission, swap, and fee by deal for one demo account and a
half-open UTC interval. It keeps deposits and other operations visible without
allocating them to a strategy or claiming account-wide net profit.

## Start with Episode 002: getting bars is simple

On Windows, open MetaTrader 5, log in to a demo account, then:

```powershell
pip install MetaTrader5 pandas
python examples/ep002_mt5_minimal.py
```

The first example does only four conceptual things:

```text
initialize MT5
→ select symbol
→ copy H1 bars
→ DataFrame
```

Only after that connection is clear do we add request semantics, validation,
raw-response preservation, rejection evidence, and manifests.

## Published-series lineage

```text
EP002 DATA
accepted H1 snapshot + manifest
        ↓
EP003 TARGET
H1 next-hour direction
        ↓
EP004 FEATURE SET
frozen point-in-time inputs
        ↓
EP005 BASELINE
B0 / B1 / B2
```

Episode 005 consumes the target and feature set created by Episodes 003 and 004;
it does not redefine them.

## Minimal examples vs measured experiments

The files under `examples/` are deliberately short teaching examples. They show
one idea at a time and may omit safeguards that would distract from that idea.

Measured results used in the video series must come from the full
`experiments/` implementation and its recorded artifacts, not from the minimal
examples.

## Principles

- make the first working example easy to understand;
- then make assumptions explicit;
- no future information in model inputs;
- explicit market-data request and time semantics;
- raw responses are preserved separately from accepted datasets;
- unresolved data problems do not silently become successful exports;
- chronological evaluation for time-series experiments;
- reproducible configs, manifests, and reports;
- simple baselines before complex models;
- negative results stay visible;
- no profitability claims.

## Development

```bash
python -m venv .venv
# activate the environment
python -m pip install -e ".[dev]"
pytest
```

Large broker datasets are not committed. Use validated local snapshots and keep
their hashes, request contract, provenance, environment, and timestamp coverage
in run manifests.
