import os
import urllib.parse
import pandas as pd
import plotly.express as px
import streamlit as st
from datetime import datetime
from app.schemas import ReviewRequest
from app.ml_inference import classify_review_aspects
from app.rag_pipeline import index_brand_policy, retrieve_brand_context
from app.llm_generator import generate_review_response

st.set_page_config(
    page_title="Google Maps Reputation Engine",
    page_icon="⭐",
    layout="wide",
)

# Initialize shared session state so Tab 1 live reviews flow directly into Tab 2 Batch Audit
if "batch_reviews_df" not in st.session_state:
    sample_path = os.path.join("data", "sample_reviews.csv")
    if os.path.exists(sample_path):
        st.session_state.batch_reviews_df = pd.read_csv(sample_path)
    else:
        st.session_state.batch_reviews_df = pd.DataFrame(
            columns=["date", "reviewer_name", "rating", "review_text"]
        )

# --- Sidebar: Multi-Tenant Business Profile & Live Qdrant Policy Indexing ---
with st.sidebar:
    st.header("🏢 Business Profile & Policy")
    st.caption("Customize recovery rules for any local business (indexed live into Qdrant RAG).")

    biz_name = st.text_input("Business Name", value="Koregaon Brew & Bites")
    brand_voice = st.selectbox(
        "Brand Voice",
        [
            "Warm, empathetic, solution-oriented",
            "Professional, clinical, reassuring",
            "Energetic, friendly, modern",
            "Formal, concise, executive",
        ],
    )
    custom_rules = st.text_area(
        "Recovery Offer & Escalation Rules",
        value=(
            "For 1-2 star reviews involving service_speed, hygiene, or product_quality, "
            "apologize sincerely without excuses and offer a complimentary specialty coffee or "
            "dessert voucher on their next visit."
        ),
        height=130,
    )

    if st.button("💾 Save & Index Brand Policy", use_container_width=True):
        policy_doc = (
            f"Business: {biz_name}\n"
            f"Brand Voice: {brand_voice}\n"
            f"Recovery & Escalation Policy: {custom_rules}"
        )
        index_brand_policy(biz_name, policy_doc)
        st.success(f"Indexed policy for '{biz_name}' into Qdrant!")

# --- Main Header ---
st.title("⭐ Google Maps Review & Local Reputation Engine")
st.caption(
    "ML Aspect Classification (DistilBERT) + Brand Policy RAG (Qdrant) + GenAI Reply Synthesis (Gemini)"
)

tab1, tab2 = st.tabs(["💬 Live Review Responder", "📊 Batch Root-Cause Audit"])

# === TAB 1: Live Single Review Responder ===
with tab1:
    col_in, col_out = st.columns([1, 1.15], gap="large")

    with col_in:
        active_biz = st.text_input("Business Name", value=biz_name, key="tab1_biz")
        reviewer_name = st.text_input("Reviewer Name", value="Aarav")
        rating = st.slider("Star Rating", min_value=1, max_value=5, value=1)
        review_text = st.text_area(
            "Customer Google Review",
            value="Waited 40 minutes for cold coffee and the table was sticky.",
            height=115,
        )
        run_single = st.button("Generate Reply & Alert", type="primary", use_container_width=True)

    with col_out:
        if run_single:
            if not review_text.strip():
                st.warning("Please enter a customer review first.")
            else:
                with st.spinner("Analyzing aspects, retrieving policy, and drafting reply..."):
                    req = ReviewRequest(
                        business_name=active_biz,
                        reviewer_name=reviewer_name,
                        rating=rating,
                        review_text=review_text,
                    )
                    aspects, urgency = classify_review_aspects(req.review_text, req.rating)
                    context = retrieve_brand_context(req.business_name, req.review_text)
                    result = generate_review_response(req, aspects, urgency, context)

                    # Append live review into shared Batch Audit DataFrame
                    new_row = pd.DataFrame(
                        [
                            {
                                "date": datetime.now().strftime("%Y-%m-%d"),
                                "reviewer_name": reviewer_name,
                                "rating": rating,
                                "review_text": review_text,
                            }
                        ]
                    )
                    st.session_state.batch_reviews_df = pd.concat(
                        [st.session_state.batch_reviews_df, new_row], ignore_index=True
                    )

                m1, m2 = st.columns(2)
                m1.metric("Detected Aspects", ", ".join(result.aspects))
                m2.metric("Escalation Urgency", result.urgency)

                st.subheader("Ready-to-Post Google Maps Reply")
                st.code(result.public_reply, language=None)

                st.subheader("Owner WhatsApp Escalation Alert")
                if result.urgency == "High":
                    st.error(result.owner_whatsapp_alert)
                elif result.urgency == "Medium":
                    st.warning(result.owner_whatsapp_alert)
                else:
                    st.info(result.owner_whatsapp_alert)

                wa_text = urllib.parse.quote(result.owner_whatsapp_alert)
                st.link_button(
                    "📲 Send Alert via WhatsApp",
                    f"https://wa.me/?text={wa_text}",
                    use_container_width=True,
                )
                st.caption("✅ Automatically synced to Tab 2 (Batch Root-Cause Audit).")
        else:
            st.info("Enter a review on the left and click **Generate Reply & Alert** to test the pipeline.")

# === TAB 2: Batch Root-Cause Audit ===
with tab2:
    st.subheader("Monthly Complaint Breakdown & Bulk Reply Generator")
    uploaded_csv = st.file_uploader(
        "Upload Google Maps Reviews CSV (columns: date, reviewer_name, rating, review_text)",
        type=["csv"],
    )

    if uploaded_csv is not None:
        df_audit = pd.read_csv(uploaded_csv)
    else:
        df_audit = st.session_state.batch_reviews_df.copy()
        st.caption(
            f"Showing {len(df_audit)} reviews (includes default sample dataset + live reviews submitted in Tab 1)."
        )

    if st.button("🚀 Run Root-Cause Audit", type="primary"):
        if df_audit.empty:
            st.warning("No reviews available to audit.")
        else:
            records = []
            aspect_counts = {}
            with st.spinner("Running batch classification, RAG policy lookup, and Gemini synthesis..."):
                for _, row in df_audit.iterrows():
                    r_name = str(row.get("reviewer_name", "Customer"))
                    r_rating = int(row.get("rating", 3))
                    r_text = str(row.get("review_text", ""))
                    r_date = str(row.get("date", datetime.now().strftime("%Y-%m-%d")))

                    req = ReviewRequest(
                        business_name=biz_name,
                        reviewer_name=r_name,
                        rating=r_rating,
                        review_text=r_text,
                    )
                    aspects, urgency = classify_review_aspects(r_text, r_rating)
                    context = retrieve_brand_context(biz_name, r_text)
                    res = generate_review_response(req, aspects, urgency, context)

                    for asp in aspects:
                        aspect_counts[asp] = aspect_counts.get(asp, 0) + 1

                    records.append(
                        {
                            "Date": r_date,
                            "Reviewer": r_name,
                            "Rating": r_rating,
                            "Review": r_text,
                            "Aspects": ", ".join(aspects),
                            "Urgency": urgency,
                            "Drafted Reply": res.public_reply,
                        }
                    )

            out_df = pd.DataFrame(records)

            if aspect_counts:
                chart_df = pd.DataFrame(
                    {"Aspect": list(aspect_counts.keys()), "Mentions": list(aspect_counts.values())}
                ).sort_values("Mentions", ascending=False)
                fig = px.bar(
                    chart_df,
                    x="Aspect",
                    y="Mentions",
                    color="Aspect",
                    title=f"Root-Cause Issue Distribution — {biz_name}",
                )
                st.plotly_chart(fig, use_container_width=True)

            st.dataframe(out_df, use_container_width=True)

            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Audited Reviews & Replies (CSV)",
                data=csv_bytes,
                file_name="audited_google_reviews.csv",
                mime="text/csv",
                use_container_width=True,
            )