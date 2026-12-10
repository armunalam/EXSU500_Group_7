"""Streamlit interface: 12-month risk of death after surgery for IDH-wildtype glioblastoma.

Run from the repo root:   streamlit run interface/app.py
Predictions come from src/predict.py (Armun's pipeline); this page adds the layout, the
"what drives this estimate" explanation and each model's test results.
"""
import streamlit as st

import components as ui
from explain import (TRAINING_RISK, build_models, eligibility_problems, explain, model_results, models_in_order,
                     models_ready, predict_risk)

REPO_URL = "https://github.com/armunalam/EXSU500_Group_7"
NOTICE = ("<b>Course prototype for research and education only.</b> Not a medical device. "
          "Not for clinical decisions.")

st.set_page_config(page_title="Glioblastoma 12-month risk · EXSU 500 prototype", page_icon="🧠", layout="wide")
st.markdown(ui.STYLE, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def prepare_models():
    """Models are not stored on GitHub: on a fresh copy, build them once with run_all.py."""
    return (True, "") if models_ready() else build_models()


if not models_ready():
    with st.spinner("Preparing the models for first use: downloading the data and training (about 1-2 minutes)..."):
        ready, log = prepare_models()
    if not ready:
        st.error("The models could not be built. Run `python run_all.py` from the repo root and check the log below.")
        st.code(log)
        st.stop()

# ---------------------------------------------------------------- sidebar: notice, model, about
with st.sidebar:
    st.markdown(ui.notice(NOTICE), unsafe_allow_html=True)  # sidebar stays visible while scrolling
    try:
        models = models_in_order()
    except FileNotFoundError:
        st.error("No trained models found. Put the model files and manifest.json in the models/ folder.")
        st.stop()
    labels = dict(models)
    model_key = st.selectbox("Model", list(labels), format_func=labels.get)
    with st.expander("About this model", expanded=False):
        st.markdown(
            "- **Intended use:** teaching example of a survival risk model for adults with resected, "
            "newly diagnosed IDH-wildtype glioblastoma.\n"
            "- **Trained on:** UPenn-GBM (n = 499). **Tested once on:** UCSF-PDGM (n = 326).\n"
            "- **Inputs:** age, sex, extent of resection, MGMT promoter status.\n"
            "- **Do not use for:** biopsy-only, IDH-mutant or recurrent tumours, children, or any "
            "clinical decision.\n"
            "- EXSU 500 Group 7, McGill University. Built with AI coding assistance; reviewed by the authors.")

# ---------------------------------------------------------------- header
st.title("12-month risk after glioblastoma surgery")
st.caption("Estimated chance of death within 12 months of surgery, from four routinely recorded factors. "
           f"EXSU 500 Group 7 · [Code and paper on GitHub]({REPO_URL})")
st.markdown(ui.notice(NOTICE), unsafe_allow_html=True)

left, right = st.columns([1, 1.6], gap="large")

# ---------------------------------------------------------------- inputs
with left:
    st.subheader("Patient")
    with st.form("patient"):
        idh_ok = st.checkbox("Tumour confirmed **IDH-wildtype**", value=False,
                             help="The model is not valid for IDH-mutant or untested tumours.")
        resected = st.checkbox("Patient had a **resection** (not biopsy only)", value=False,
                               help="Biopsy-only patients were excluded when the model was built.")
        age = st.number_input("Age at surgery (years)", min_value=18, max_value=100, value=63, step=1)
        sex = st.radio("Sex", ["F", "M"], horizontal=True, format_func={"F": "Female", "M": "Male"}.get)
        eor = st.selectbox("Extent of resection", ["GTR", "non-GTR", "unknown"],
                           format_func={"GTR": "Gross total (≥90%)", "non-GTR": "Less than gross total",
                                        "unknown": "Unknown"}.get)
        mgmt = st.selectbox("MGMT promoter status", ["unmethylated", "methylated", "unknown"],
                            format_func={"unmethylated": "Unmethylated", "methylated": "Methylated",
                                         "unknown": "Unknown / not tested"}.get)
        submitted = st.form_submit_button("Estimate risk", type="primary", use_container_width=True)

# ---------------------------------------------------------------- result
with right:
    if not submitted:
        st.info("Enter the patient's details and press **Estimate risk**.")
        st.stop()
    not_eligible = eligibility_problems(idh_ok, resected)
    if not_eligible:  # outside the population the model was built for: explain, give no estimate
        for p in not_eligible:
            st.warning(p)
        st.stop()
    patient = {"age": age, "sex": sex, "eor": eor, "mgmt": mgmt}
    try:
        risk = predict_risk(model_key, patient)
        why = explain(model_key, patient)
    except ValueError as e:  # invalid input: show Armun's readable message instead of crashing
        st.error(str(e))
        st.stop()
    except Exception as e:  # e.g. a damaged model file or the wrong scikit-learn version
        st.error(f"The model could not make a prediction: {e}")
        st.stop()

    results = model_results(model_key)
    st.markdown(ui.risk_card(risk, TRAINING_RISK, labels[model_key]), unsafe_allow_html=True)
    st.markdown(ui.drivers(why), unsafe_allow_html=True)
    st.markdown(ui.reliability(results["auroc"], results["oe"]), unsafe_allow_html=True)
    with st.expander("Show as a table"):
        table = why.assign(
            value=[ui.describe(f, v, r).split(" vs ")[0] for f, v, r in zip(why.factor, why.value, why["compared with"])],
            **{"compared with": [ui.WORDS.get(r, r) if f != "Age" else f"{float(r):.0f} (median)"
                                 for f, r in zip(why.factor, why["compared with"])],
               "change in risk": (why["change in risk"] * 100).round(1)})
        st.dataframe(table.rename(columns={"change in risk": "change (percentage points)"}),
                     hide_index=True, use_container_width=True)
