import streamlit as st
import pandas as pd
from app.schemas import ReviewRequest
from app.ml_inference import AspectClassifier
from app.rag_pipeline import index_brand_docs, retrieve_brand_context
from app.llm_generator import generate_review_response

st.set_page_config(page_title="Google Maps Reputation Engine", page_icon="⭐", layout="wide")

@st.cache_resource
def init_engine():
    index_brand_docs()
    return AspectClassifier()

classifier = init_engine()

st.title("⭐ Google Maps Review & Local Reputation Engine")
st.caption("ML Aspect Classification (DistilBERT) + Brand Policy RAG (Qdrant) + GenAI Reply Synthesis (Groq)")

tab1, tab2 = st.tabs(["💬 Live Review Responder", "📊 Batch Root-Cause Audit"])

with tab1:
    col1, col2 = st.columns([1, 1])
    with col1:
        business_name = st.text_input("Business Name", value="Koregaon Brew & Bites")
        reviewer_name = st.text_input("Reviewer Name", value="Aarav")
        rating = st.slider("Star Rating", 1, 5, 2)
        review_text = st.text_area(
            "Google Maps Review Text",
            value="Waited 40 minutes for cold coffee and the table was sticky.",
            height=120,
        )
        analyze_btn = st.button("Generate Reply & Alert", type="primary")

    with col2:
        if analyze_btn and review_text.strip():
            with st.spinner("Analyzing sentiment, retrieving brand rules & drafting reply..."):
                req = ReviewRequest(
                    business_name=business_name,
                    reviewer_name=reviewer_name,
                    rating=rating,
                    review_text=review_text,
                )
                aspects, urgency = classifier.predict(req.review_text, req.rating)
                context = retrieve_brand_context(f"{req.business_name} {req.review_text}")
                result = generate_review_response(req, aspects, urgency, context)

            st.subheader("1. ML Aspect & Urgency Detection")
            st.write(f"**Urgency:** {result.urgency} | **Detected Issues:** {', '.join(result.aspects)}")

            st.subheader("2. Ready-to-Post Google Maps Reply")
            st.success(result.public_reply)

            st.subheader("3. Owner WhatsApp Alert")
            if result.urgency == "High":
                st.error(result.owner_whatsapp_alert)
            else:
                st.info(result.owner_whatsapp_alert)

with tab2:
    st.subheader("Monthly Operational Complaint Breakdown")
    uploaded = st.file_uploader("Upload Google Maps Reviews CSV (columns: reviewer_name, rating, review_text)", type=["csv"])
    df = pd.read_csv(uploaded) if uploaded else pd.read_csv("data/sample_reviews.csv")

    st.dataframe(df, use_container_width=True)

    if st.button("Run Root-Cause Audit"):
        all_aspects = []
        for _, row in df.iterrows():
            aspects, _ = classifier.predict(str(row["review_text"]), int(row["rating"]))
            all_aspects.extend(aspects)

        counts = pd.Series(all_aspects).value_counts()
        st.bar_chart(counts)
