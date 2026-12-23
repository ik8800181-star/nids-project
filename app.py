"""Network Intrusion Detection System - Streamlit web app.
Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st
from nids_model import NIDSModel

st.set_page_config(page_title="Network Intrusion Detection", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_model():
    return NIDSModel.load("model/nids_model.json")


try:
    model = get_model()
except FileNotFoundError:
    st.error("model/nids_model.json not found. Run `python export_model.py` first.")
    st.stop()

spec, feats, stats = model.spec, model.features, model.spec["feature_stats"]
is_small = {f: stats[f]["max"] <= 1.0 for f in feats}      # rates and 0/1 flags


def load_example(kind):
    for f in feats:
        v = spec["examples"][kind][f]
        st.session_state[f"in_{f}"] = float(v) if is_small[f] else int(v)


st.title("🛡️ Network Intrusion Detection System")
st.caption("Logistic Regression trained from scratch on network-connection records. "
           "Enter the features of one connection to classify it as **Normal** or **Attack**.")

tab1, tab2, tab3 = st.tabs(["Single connection", "Batch (CSV)", "About the model"])

# ---------------- Single prediction ----------------
with tab1:
    c1, c2, _ = st.columns([1, 1, 4])
    c1.button("Load normal example", on_click=load_example, args=("normal",))
    c2.button("Load attack example", on_click=load_example, args=("attack",))

    for f in feats:                                         # defaults on first run
        if f"in_{f}" not in st.session_state:
            m = stats[f]["median"]
            st.session_state[f"in_{f}"] = float(m) if is_small[f] else int(m)

    cols = st.columns(3)
    values = {}
    for i, f in enumerate(feats):
        with cols[i % 3]:
            if is_small[f]:
                values[f] = st.number_input(f, min_value=0.0, step=0.01, format="%.2f", key=f"in_{f}")
            else:
                values[f] = st.number_input(f, min_value=0, step=1, key=f"in_{f}")

    if st.button("Predict", type="primary"):
        prob = float(model.predict_proba(values)[0])
        st.divider()
        left, right = st.columns([1, 2])
        with left:
            if prob >= 0.5:
                st.error("🚨 ATTACK detected")
            else:
                st.success("✅ Normal traffic")
            st.metric("Probability of attack", f"{prob:.1%}")
            st.progress(min(max(prob, 0.0), 1.0))
            out_of_range = [f for f in feats if values[f] > stats[f]["max"]]
            if out_of_range:
                st.warning("Outside the training range (prediction less reliable): " + ", ".join(out_of_range))
        with right:
            st.markdown("**Why?** Contribution of each feature to the attack score "
                        "(positive = toward attack, negative = toward normal)")
            contrib = pd.Series(model.contributions(values)).sort_values()
            st.bar_chart(contrib)

# ---------------- Batch ----------------
with tab2:
    st.write("Upload a CSV containing these columns: " + ", ".join(f"`{f}`" for f in feats))
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [f for f in feats if f not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            data["attack_probability"] = model.predict_proba(data)
            data["prediction"] = (data["attack_probability"] >= 0.5).map({True: "Attack", False: "Normal"})
            st.write(f"{len(data)} rows - {(data['prediction'] == 'Attack').sum()} flagged as attacks")
            if "label" in data.columns:
                acc = ((data["attack_probability"] >= 0.5).astype(int) == data["label"]).mean()
                st.metric("Accuracy on uploaded labelled data", f"{acc:.2%}")
            st.dataframe(data.head(200))
            st.download_button("Download predictions", data.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")

# ---------------- About ----------------
with tab3:
    m = spec["test_metrics"]
    st.subheader("Model")
    st.write(spec["model"] + " - features are standardised (mean 0, std 1), then "
             "p(attack) = sigmoid(w·x + b); classified as Attack if p >= 0.5.")
    a, b, c = st.columns(3)
    a.metric("Test accuracy", f"{m['accuracy']:.2%}")
    b.metric("Attack recall", f"{m['per_class']['1']['recall']:.2%}")
    c.metric("Macro-F1", f"{m['macro_f1']:.3f}")
    cm = m["confusion_matrix"]
    st.write("Confusion matrix (held-out test set)")
    st.table(pd.DataFrame(cm, index=["Actual Normal", "Actual Attack"], columns=["Pred Normal", "Pred Attack"]))
    st.write("Learned weights (standardised features)")
    st.bar_chart(pd.Series(dict(zip(feats, spec["weights"]))).sort_values())
