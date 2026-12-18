# Multi-Layer AI Decision Support for Supply Chain Risk

**Bachelor's thesis project (ENM457/458, Industrial Engineering, Eskişehir Technical University, 2025–2026).**
2nd place, ESTU Faculty of Engineering Industry Projects Competition (2026). Published as a book chapter (ICAME 2026).

Three AI agents for a tile and sanitaryware manufacturer, behind one local web app:

| Agent | Question it answers | Methods |
|---|---|---|
| **Stock-out risk** | Which products are at risk of stock-out or excess stock? | Random Forest, Gradient Boosting, Decision Tree, SVM, Logistic Regression |
| **Subcontract stock risk** | Which subcontractor batches are ageing, and which suppliers need escalation? | XGBoost, Random Forest, SVM, Isolation Forest; rule-based action engine |
| **Purchasing escalation forecast** | Will diesel, electricity (PTF) or FX prices trigger a contract escalation clause? | Naive/drift, SARIMA, Holt-Winters, Ridge, Prophet; walk-forward validation |

On top of the models sits an **LLM chat layer** (Anthropic Claude) that explains results and suggests actions, and
a **UiPath RPA layer** that the agents can trigger (report extraction, supplier updates, alert e-mails).

> **About the data.** The real project used confidential ERP exports from a manufacturing company. None of that data is
> in this repository. `data/generate_synthetic_data.py` creates fully synthetic files with the same column structure,
> and every company, supplier, product and code name here is fictional ("Demo Tiles Co.", "Beta Ceramics", …).
> Numbers you get from the synthetic data will differ from the thesis results below.

![Landing page](docs/img/01_landing.png)

## Architecture

```mermaid
flowchart LR
    ERP[(ERP exports<br/>stock, sales, subcontract)] --> S[Stock-out risk agent]
    ERP --> F[Subcontract risk agent]
    PUB[(Public prices<br/>diesel, PTF, FX)] --> E[Escalation forecast agent]
    S & F & E --> API[Flask server<br/>proxy.py]
    API --> UI[Web dashboards<br/>+ chat]
    UI -- question --> API
    API -- masked prompt --> MASK[Privacy layer<br/>gizlilik.py]
    MASK --> LLM[Claude API]
    API -- trigger --> RPA[UiPath robots]
```

## Highlights

### 1. Finding and fixing data leakage
The first version of the subcontract model scored a Macro F1 of **0.996** — too good to be true. The risk label was
defined by thresholds on *days in stock*, and *days in stock* was also a model input, so the model was simply
re-learning the labelling rule (a 5-leaf decision tree on that one feature alone reached 0.994). The same batch also
appeared in both train and test folds across the 14 weekly reports.

The fix: remove days-in-stock and its derivatives from the inputs (11 → 8 features) and use batch-grouped
cross-validation (`StratifiedGroupKFold`, k=7), with supplier statistics computed inside each fold.

| Subcontract model (real data) | Leaky setup | Leak-free Macro F1 |
|---|---|---|
| Random Forest | 0.9945 | **0.3220** |
| XGBoost | 0.9964 | 0.3160 |
| SVM (linear) | 0.9809 | 0.2252 |
| Majority-class baseline | — | 0.1185 |

The honest conclusion: without days-in-stock the current features carry limited signal, so the operational risk
class is set by explicit rules and the ML prediction is shown separately and labelled as such. The pipeline still
measures the leaky setup next to the leak-free one (`veri_sizintisi` in the output) so the difference stays visible.
The stock-out model went through the same review (v3 uses structural product features only; best Macro F1 ≈ 0.45 on
10,241 products, every model's train–test gap under 5 points).

### Follow-up: an early-warning model, and a second kind of leakage
After the thesis I reframed the subcontract question so that it is useful *before* a batch becomes critical:
**"Will a batch that is under 60 days today cross 60 days within the next 4 weeks?"** Today's days-in-stock is now a
legitimate input (it is known at prediction time); the uncertainty is whether the batch is consumed in time.
`fason_risk/fason_erken_uyari.py` builds one observation per batch and week (912 observations, 7.5 % positive on the
real data) and evaluates it in two ways:

| Model (real data) | Batch-grouped CV | Rolling-origin (train on the past, predict the next week) |
|---|---|---|
| Random Forest | ROC-AUC 0.88 · PR-AUC 0.63 | ROC-AUC 0.70 · PR-AUC 0.11 |
| XGBoost | ROC-AUC 0.90 · PR-AUC 0.60 | ROC-AUC 0.48 · PR-AUC 0.07 |
| Rule: days in stock ≥ 32 | ROC-AUC 0.68 · PR-AUC 0.13 | **ROC-AUC 0.94 · PR-AUC 0.18** |

Batch-grouped CV mixes weeks, so the model learns from the future and looks strong. Under a strict rolling-origin
evaluation — training only on observations whose 4-week label window had already closed — the simple rule wins:
14 weekly reports (14 positive cases in the test weeks) are not enough history for the models to generalise.
The system therefore keeps the rule for alerts; the ML models are worth revisiting once a year of weekly reports exists.

### 2. Privacy by design for the LLM layer
The browser never calls the LLM directly. Every request goes through `proxy.py`, and `gizlilik.py` replaces
company, supplier, product, series and material/batch codes with pseudonyms (`Sanitary Firm`, `TEDARIKCI_01`,
`URUN_0001`, `SERI_001`, `KOD_0001`) **before** anything leaves the machine. The mapping lives only in memory.
Numbers (days, quantities, scores) are kept so the analysis still works. The dashboards show pseudonyms too, so
screenshots and presentations never expose real names. `kontrol.py` tests this end to end.

```text
in : Sen Demo Tiles Co. ajanısın. Beta Ceramics'nun partisi K104455R2210DEMO00001, ...
out: Sen Sanitary Firm ajanısın. TEDARIKCI_01'nun partisi KOD_0001, ...
```

### 3. Agents that act, not only predict
Each risk class maps to a concrete action (e.g. "freeze the open order and prepare a stock-reduction plan"), and the
subcontract agent can trigger UiPath processes from the dashboard (simulation mode when UiPath is not installed).

| Stock-out risk agent | Subcontract risk agent |
|---|---|
| ![Stock agent](docs/img/02_stock_agent.png) | ![Subcontract agent](docs/img/03_subcontractor_agent.png) |

## Run it

Python 3.10+.

```bash
pip install -r requirements.txt
python data/generate_synthetic_data.py   # creates the synthetic input files
python kontrol.py                        # end-to-end check: 5 steps, about 2 minutes
python proxy.py                          # http://localhost:5001
```

The chat panels need an Anthropic API key. Copy `.env.example` to `.env` and fill it in; everything else runs without it.
Run the agents one by one:

```bash
python stok_risk/stok_risk_modeller.py   # outputs in stok_risk/ciktilar/
python fason_risk/fason_stok_ai.py       # fason_risk/fason_analiz_sonuc.json  (--grid for hyperparameter tables)
python fason_risk/fason_erken_uyari.py   # early-warning follow-up: fason_risk/erken_uyari_sonuc.json
cd talep_tahmini && python calistir.py   # needs the CSVs from the *_indir.py scripts (internet, EPİAŞ account)
```

## Repository layout

| Path | Content |
|---|---|
| `proxy.py` | Flask server: background analysis + cache, live risk prediction, UiPath triggers, LLM proxy |
| `gizlilik.py` | Pseudonymisation layer for everything sent to the LLM |
| `stok_risk/` | Stock-out risk agent |
| `fason_risk/` | Subcontract stock risk agent |
| `talep_tahmini/` | Escalation forecast agents (shared `BaseAgent`) and public-data downloaders |
| `*.html`, `sohbet.js`, `sohbet.css` | Dashboards and chat UI |
| `data/generate_synthetic_data.py` | Synthetic data generator |
| `kontrol.py` | End-to-end check |
| `rso_processes/` | Where the UiPath projects go (see `OKU.txt`) |

Code comments and variable names are in Turkish; the user interface and model answers are in English.

## Authors

- **Melissa Bilge Karadere** — stock-out risk agent
- **Kutay Pekşen** — subcontract stock risk agent
- **Deniz İlaslan** — purchasing escalation forecast agent

Bachelor's thesis, Department of Industrial Engineering, Eskişehir Technical University.
