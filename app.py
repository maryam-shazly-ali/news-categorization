import pandas as pd
import streamlit as st

from model.predict import get_backend_name, inference
from model.preprocess import extract_text_from_url

st.set_page_config(page_title="News Categorizer", page_icon="📰", layout="centered")

EXAMPLES = {
    "Sports": "Liverpool came from behind to beat Manchester City 3-2 at Anfield on Sunday, "
              "with a stoppage-time penalty sealing the win and moving them top of the table.",
    "Business": "Shares of the chipmaker jumped 8% after it reported quarterly revenue above "
                "analyst expectations and raised its full-year profit forecast.",
    "Sci/Tech": "Researchers unveiled a new open-source language model that runs on a laptop, "
                "and released the training code and weights for the research community.",
    "World": "Foreign ministers from the region met in Geneva on Monday to discuss a ceasefire "
             "proposal and the delivery of humanitarian aid.",
}

st.title("📰 News Categorizer")
st.caption("Paste an article or a link and get its topic: World, Sports, Business or Sci/Tech.")

try:
    st.sidebar.markdown(f"**Model:** {get_backend_name()}")
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
st.sidebar.markdown("Trained on the AG News dataset (4 classes).")

if "text" not in st.session_state:
    st.session_state.text = ""

tab_text, tab_url = st.tabs(["✍️ Paste text", "🔗 From URL"])

with tab_text:
    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (name, ex) in zip(cols, EXAMPLES.items()):
        if col.button(name, use_container_width=True):
            st.session_state.text = ex
    text = st.text_area("Article text", key="text", height=200,
                        placeholder="Paste a headline or a full article here...")
    go_text = st.button("Classify", type="primary", key="go_text")

with tab_url:
    url = st.text_input("Article URL", placeholder="https://...")
    go_url = st.button("Fetch & classify", type="primary", key="go_url")

source_text = None
if go_text:
    source_text = text
elif go_url:
    try:
        with st.spinner("Fetching article..."):
            source_text = extract_text_from_url(url)
        with st.expander("Extracted text"):
            st.write(source_text[:3000] + ("..." if len(source_text) > 3000 else ""))
    except Exception as e:
        st.error(str(e))

if source_text is not None:
    try:
        with st.spinner("Classifying..."):
            result = inference(source_text)
    except ValueError as e:
        st.warning(str(e))
    else:
        st.subheader(f"Predicted category: {result['label']}")
        st.metric("Confidence", f"{result['confidence']:.1%}")
        df = pd.DataFrame({"probability": result["scores"]}).sort_values("probability", ascending=False)
        st.bar_chart(df)
        if result["confidence"] < 0.6:
            st.info("The model is not very sure — the article may overlap several topics.")
