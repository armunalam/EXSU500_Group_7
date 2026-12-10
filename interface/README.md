# Interface (EXSU 500, Group 7)

A small Streamlit app that takes age, sex, extent of resection and MGMT status and shows the
model's predicted risk of death within 12 months of surgery, how reliable that estimate is, and
which factors push it up or down.

**Course prototype for research and educational purposes only. Not a medical device. Not for clinical use.**

## Files
- `app.py` – the Streamlit page (layout and inputs).
- `explain.py` – adds each model's UCSF test results (from `models/manifest.json`) and the "what drives this estimate" explanation. Loading models, checking inputs and predicting are done by `src/predict.py`.
- `components.py` – the HTML pieces of the result panel (risk card, driver bars, reliability tiles).
- `test_app.py` – tests (`python -m pytest interface`).
- `requirements.txt` – package versions (scikit-learn must match the version the models were saved with).
- `../.streamlit/config.toml` – the colour theme.

## Run it
1. **Get the models.** Run `python run_all.py` from the repo root. It trains the models and writes them,
   with `manifest.json`, to `models/`, which is where the interface reads them from (same file names).
   Models are not stored on GitHub: on a fresh copy (e.g. the deployed app), the app runs `run_all.py`
   itself the first time it starts, which takes about 1-2 minutes.
2. Use Python 3.9–3.12, then `pip install -r interface/requirements.txt`.
   scikit-learn must be **1.5.1**, the version the models were saved with; other versions fail to load them.
3. From the repo root: `streamlit run interface/app.py`

## How the explanation works
For each factor, the app compares the patient's risk with the risk if only that factor were set to
a reference value (median training age, female, gross total resection, MGMT unknown). The
difference is that factor's contribution. It works for any model, not just linear ones.

Built with AI coding assistance (Claude); reviewed and tested by the authors.
