import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.database import clear_custom_reviews, init_db, load_all_reviews, save_review
from app.llm_generator import generate_response_and_alert
from app.ml_inference import AspectClassifier
from app.rag_pipeline import BrandKnowledgeRAG
from app.schemas import ReviewRequest

st.set_page_config(page_title="Google Maps Reputation Engine", page_icon="⭐", layout="wide")


@st.cache_resource
def load_engines():
    init_db()
    clf = AspectClassifier()
    rag = BrandKnowledgeRAG()
    return clf, rag


clf, rag = load_engines()

# --- SIDEBAR: BRAND PROFILE & LIVE RAG POLICY INDEXER ---
with st.sidebar:
    st.header("🏢 Business Profile & Policy")
    st.caption("Customize recovery rules for any local business (indexed live into Qdrant RAG).")
    sb_business = st.text_input("Sidebar Business Name", value="Koregaon Brew & Bites")
    voice_options = [
        "Warm, empathetic, solution-oriented",
        "Luxury, refined, concierge-level",
        "Friendly, energetic, neighborhood-cafe",
        "Clinical, reassuring, professional",
    ]
    brand_voice = st.selectbox(
        "Brand Voice (Select or type your own)",
        options=voice_options,
        index=0,
        accept_new_options=True,
    )
    policy_rules = st.text_area(
        "Recovery Offer & Escalation Rules",
        value=(
            "For 1-2 star reviews involving service_speed, hygiene, or product_quality, "
            "apologize sincerely without excuses and offer a complimentary specialty coffee "
            "or dessert voucher on their next visit."
        ),
        height=130,
    )
    if st.button("💾 Save & Index Brand Policy"):
        rag.index_custom_policy(sb_business, brand_voice, policy_rules)
        st.success(f"Indexed live policy for **{sb_business}** into Qdrant!")

st.title("⭐ Google Maps Review & Local Reputation Engine")
st.caption(
    "ML Aspect Classification (DistilBERT) + Brand Policy RAG (Qdrant) + "
    "GenAI Reply Synthesis (Gemini) + SQLite Persistence"
)

tab1, tab2 = st.tabs(["💬 Live Review Responder", "📊 Batch Root-Cause Audit"])

# --- TAB 1: LIVE REVIEW RESPONDER ---
with tab1:
    st.caption("⚡ Quick Demo Presets (1-Click Fill):")
    p1, p2, p3 = st.columns(3)
    if p1.button("😡 1-Star Hinglish"):
        st.session_state["preset_rev"] = "Biryani ekdam kadak hoti pan service khup slow hoti ani table ghaan hota"
        st.session_state["preset_rat"] = 1
    if p2.button("⚠️ 2-Star Hygiene"):
        st.session_state["preset_rev"] = "Washroom was dirty and plates were not cleaned properly"
        st.session_state["preset_rat"] = 2
    if p3.button("⭐ 5-Star Happy"):
        st.session_state["preset_rev"] = "Amazing cold brew and super friendly staff! Best cafe in Pune."
        st.session_state["preset_rat"] = 5

    c1, c2 = st.columns([2, 1])
    with c1:
        business_name = st.text_input("Business Name", value=sb_business)
        reviewer_name = st.text_input("Reviewer Name", value="Aarav")
    with c2:
        rating = st.slider("Star Rating", 1, 5, st.session_state.get("preset_rat", 2))

    review_text = st.text_area(
        "Customer Google Review (Press Ctrl+Enter or Click Generate)",
        value=st.session_state.get("preset_rev", "Waited 40 minutes for cold coffee and the table was sticky."),
        height=100,
    )

    if st.button("🚀 Generate Reply & Alert", type="primary"):
        req = ReviewRequest(
            business_name=business_name,
            reviewer_name=reviewer_name,
            rating=rating,
            review_text=review_text,
        )
        with st.spinner("Running DistilBERT + Qdrant RAG + Gemini..."):
            aspects, urgency = clf.predict(req.review_text, req.rating)
            policy = rag.retrieve_policy(req.business_name, req.review_text)
            public_reply, whatsapp_alert = generate_response_and_alert(req, aspects, urgency, policy)
            save_review(
                business_name=req.business_name,
                reviewer_name=req.reviewer_name,
                rating=req.rating,
                review_text=req.review_text,
                aspects=aspects,
                urgency=urgency,
                public_reply=public_reply,
                whatsapp_alert=whatsapp_alert,
            )

        m1, m2 = st.columns(2)
        m1.info(f"**Detected Aspects:** {', '.join(aspects)}")
        if urgency == "High":
            m2.error(f"**Urgency Level:** {urgency}")
        elif urgency == "Medium":
            m2.warning(f"**Urgency Level:** {urgency}")
        else:
            m2.success(f"**Urgency Level:** {urgency}")

        st.subheader("📝 Public Google Maps Reply")
        st.success(public_reply)

        st.subheader("📲 Owner Escalation Alert (WhatsApp)")
        st.warning(whatsapp_alert)

# --- TAB 2: BATCH ROOT-CAUSE AUDIT ---
with tab2:
    st.subheader("Monthly Operational Complaint Breakdown & Batch Reply Generator")
    uploaded = st.file_uploader("Upload Google Maps Reviews CSV (columns: reviewer_name, rating, review_text)", type=["csv"])
    df = pd.read_csv(uploaded) if uploaded else load_all_reviews()

    total_revs = len(df)
    avg_rating = round(float(df["rating"].mean()), 2) if total_revs else 0.0
    low_ratings = int((df["rating"] <= 2).sum()) if total_revs else 0

    k1, k2, k3 = st.columns(3)
    k1.metric("Total Tracked Reviews", f"{total_revs}")
    k2.metric("Average Star Rating", f"{avg_rating} / 5.0")
    k3.metric("Critical (1-2 Star) Reviews", f"{low_ratings}")

    if total_revs > 0 and "rating" in df.columns:
        rating_counts = df["rating"].value_counts().sort_index().reset_index()
        rating_counts.columns = ["Star Rating", "Count"]
        rating_counts["Star Rating"] = rating_counts["Star Rating"].astype(str) + " ⭐"
        fig = px.bar(
            rating_counts,
            x="Star Rating",
            y="Count",
            title="Star Rating Distribution (Live + Historical)",
            color="Star Rating",
            height=260,
        )
        fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(df, use_container_width=True)
    if uploaded is None and st.button("🧹 Clear Live Saved Reviews (Keep Default 5)"):
        clear_custom_reviews()
        st.rerun()

    if total_revs > 0:
        aspect_counts = {}
        for _, row in df.iterrows():
            detected, _ = clf.predict(str(row["review_text"]), int(row["rating"]))
            for asp in detected:
                aspect_counts[asp] = aspect_counts.get(asp, 0) + 1
        chart_df = pd.DataFrame(
            [{"Aspect": k, "Mentions": v} for k, v in aspect_counts.items()]
        ).sort_values("Mentions", ascending=False)
        st.bar_chart(chart_df.set_index("Aspect"))
        st.download_button(
            "⬇️ Download Audit Report CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="reputation_audit_report.csv",
            mime="text/csv",
        )