import pandas as pd
import streamlit as st
from model import train, classify

st.set_page_config(page_title="SMS Spam Detector", page_icon="✉️", layout="wide")
st.title("SMS Spam Detection System")
st.caption("Natural language processing • TF-IDF & Multinomial Naive Bayes")
st.info("This is a demonstration trained on synthetic messages. It is not a reliable real-world spam filter.")
@st.cache_resource
def get_model():
    return train()
model, report, matrix = get_model()
left, right = st.columns([1.2, 1])
with left:
    st.subheader("Check a message")
    example = st.selectbox("Example", ["Write your own", "Free prize", "Normal message"])
    defaults = {"Write your own": "", "Free prize": "Congratulations! Claim your free prize now.",
                "Normal message": "Hi, can we meet after class tomorrow?"}
    message = st.text_area("Message", value=defaults[example], key=example, height=150, max_chars=5000)
    if st.button("Classify message", type="primary"):
        try:
            label, scores = classify(model, message)
            if label == "spam":
                st.warning("Predicted class: Spam")
            else:
                st.success("Predicted class: Legitimate")
            st.bar_chart(pd.Series(scores, name="Model probability"))
            st.caption("Model probabilities are not guarantees of safety.")
        except ValueError as e:
            st.error(str(e))
with right:
    st.subheader("Test-set metrics")
    a, b, c = st.columns(3)
    a.metric("Precision", f"{report['spam']['precision']:.2f}")
    b.metric("Recall", f"{report['spam']['recall']:.2f}")
    c.metric("F1-score", f"{report['spam']['f1-score']:.2f}")
    st.markdown("**Confusion matrix** (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(matrix, index=["Actual legitimate", "Actual spam"],
                             columns=["Predicted legitimate", "Predicted spam"]))
    st.caption("The vectorizer and classifier are fit only to the training set.")
