# MediFlow AI

**GNN-Based Smart Hospital Patient Flow Digital Twin**  
MGT488 · Advanced Deep Learning · COMSATS University Islamabad

[Open the live Streamlit app](https://mediflow-ai-gnn.streamlit.app/) · [Training notebook](Model/MediFlow_Model_Training.ipynb) · [Test results](Model/Evaluation/test_metrics.csv) · [Staffing comparisons](MediFlow/outputs/simulation_results/summary.csv)

Which service desk will have at least five people waiting in 15 minutes? MediFlow learns a score for each of seven connected services. A discrete-event simulator then tests whether moving staff between desks changes waiting times. All patient flows are synthetic. This is an academic simulation with no connection to a clinical system.

## Try the live Streamlit app

The [Hospital Command Center](https://mediflow-ai-gnn.streamlit.app/) runs [MediFlow/app.py](MediFlow/app.py) with the original PyTorch checkpoint, simulation engine and dashboard. If Community Cloud has paused the app, wake it and let the model load.

1. Keep **Mode B · AI-assisted (GNN)**, **High_Congestion**, seed **42** and flexible staffing selected. Click **Start simulation**.
2. Click **Pause** when queues build up. Check **Hospital Simulation** for patients and staff at each desk. Open **AI Prediction** for the 15-minute forecasts and **Alerts & Recommendations** to inspect warnings.
3. Open **Resource Management** to see staff transfers. **Business Impact** shows the saved 100-seed study, comparisons for a single day and options for running experiments.
4. Use the sidebar to change demand, operating mode, routing probabilities or staffing. Press **Reset** to apply changes and restart the shift.

The Streamlit Community Cloud entrypoint is `MediFlow/app.py` on `main`. The repository-level [theme configuration](.streamlit/config.toml) matches the local app. [Runtime dependencies](MediFlow/requirements.txt) include the CPU build of PyTorch for the Linux deployment.

## Run the same Streamlit app locally

Use Python 3.11 and a CPU build of PyTorch. From a terminal:

```sh
git clone https://github.com/MFaizanAkram/MediFlow-AI.git
cd MediFlow-AI
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run:

```sh
python -m pip install -r MediFlow/requirements.txt
cd MediFlow
python -m pytest tests -q
python -m streamlit run app.py
```

Open http://localhost:8501. The checkpoint, node order, scaler and evaluation data are included. No external credentials or training step are required. The reference environment uses PyTorch 2.8.0 CPU, NumPy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1 and Streamlit 1.68.0. Use only trusted model files.

## Reproduce the work

Run `python -m pip install -r requirements.txt` and `python -m jupyter lab` from the repository root. Use a separate working copy if you want to keep the frozen results unchanged. Execute each notebook in order from its first cell.

1. The cleaned service table is included. To repeat cleaning, put the eight original service CSVs into a ZIP and run `python Data/prepare_data.py INPUT.zip Data`. The script reads semicolon-delimited exports.
2. [Exploration](EDA/MediFlow_AI_EDA.ipynb) examines missing timestamps, queue measurements, hourly arrivals and service transitions.
3. [Graph preparation](Model/MediFlow_Data_Improved.ipynb) builds 60 synthetic days, features and splits in `Data/Improved`. The untimed outpatient service is excluded. Model inputs are scaled using training runs only.
4. [Training](Model/MediFlow_Model_Training.ipynb) tunes the graph model and controls. Review weights, search logs, prediction rows, histories and metrics in `Model/Evaluation`. The app reads a frozen copy in `MediFlow/models/artifacts` so experimental retraining cannot silently change the demonstration.
5. From `MediFlow`, run `python scripts/run_comparison.py` for the paired experiment. Use `--seeds 5 --policy flexible` for a quick run. Both commands write to `outputs/simulation_results`, overwriting the corresponding saved results.
6. From `MediFlow`, run `python scripts/compare_strategies.py` to compare the AI and reactive strategies on the same evaluation seeds.

## What the results show

The 42/9/9 train, validation and test split keeps complete runs together. The residual graph convolutional network uses 11 inputs, two graph blocks and a width of 32. The validation F1 threshold is 0.793294. Scores rank congestion risk and are uncalibrated.

| Held-out method | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Persistence (binary) | .904 | .904 | .904 | .825 |
| Logistic regression | .917 | .904 | .910 | .976 |
| Independently tuned network without links | .924 | .896 | .910 | .978 |
| Matched network without links | .910 | .900 | .905 | .978 |
| Residual GCN | .900 | .933 | .916 | .979 |

The GCN found 252 of 270 positives overall. For desks below the threshold at observation time, it identified 11 of 26 new events with 10 false alarms. The matched comparison shows only a small ranking difference.

| Mean minutes per visit with flexible staffing | Fixed | AI-assisted | Reactive |
|---|---:|---:|---:|
| Normal | 0.85 | 0.63 | 0.65 |
| Busy | 2.88 | 1.73 | 1.65 |
| High congestion | 29.29 | 12.39 | 11.87 |

The study used 100 paired evaluation seeds (101–200), three scenarios, three strategies and two policies. It sampled demand within each scenario. A single demo day uses the midpoint. Both movable strategies use a three-person queue trigger. The AI strategy adds forecasts and a donor check. A reactive rule achieved lower average waits on busy and high-congestion days. Flexible transfers also increased delays at some donor desks. Review individual desks alongside the overall average.

### Direct comparison of transfer strategies

From `MediFlow`, run `python scripts/compare_strategies.py` against the supplied 100-seed results. For high congestion with flexible staffing, AI minus reactive averaged **+0.525 minutes per visit**. The 95% paired percentile interval was −0.131 to +1.221 minutes (10,000 bootstrap draws, seed 42). This is an exploratory comparison of the two policies.

### Reproduction checks

The 29 simulation, model and allocation tests passed on a fresh clone. Executing all three notebooks with the CPU environment above reproduced all three sets of input tensors and labels exactly. A new training run gave F1 of 0.9167 (253 true positives), compared with 0.9164 (252 true positives) for the released checkpoint. The results tables and demo use the released weights and decision cutoff. To check inference without retraining, run the model tests with `python -m pytest tests/test_gnn.py -q` from `MediFlow`.

## Data and software credits

The source is Marco Ferreira, [Synthetic Dataset of Emergency Healthcare Services](https://doi.org/10.5281/zenodo.14270002), Zenodo, 2024. The data and derived data in this repository, including the cleaned tables, generated scenarios, graph inputs and exported simulation observations, are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes include parsing, cleaning, temporal aggregation, simulated resampling and graph construction. No endorsement by the dataset author is implied.

The team trained the model in this project. Its graph operation follows [Kipf and Welling](https://arxiv.org/abs/1609.02907), and training uses [AdamW](https://arxiv.org/abs/1711.05101). Software includes [Python](https://python.org/), [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/), [scikit-learn](https://scikit-learn.org/), [joblib](https://joblib.readthedocs.io/), [NetworkX](https://networkx.org/), [Matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/), [Jupyter](https://jupyter.org/), [Streamlit](https://streamlit.io/), [Plotly](https://plotly.com/python/) and [pytest](https://pytest.org/).

