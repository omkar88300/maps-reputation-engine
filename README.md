# Google Maps Review & Local Reputation Engine

**Live Cloud Demo:** https://maps-reputation-engine-dlg3hhzhuwe5kpnsgfvxnn.streamlit.app/

An end-to-end AI reputation management platform for local businesses combining **DistilBERT Aspect Classification**, **Qdrant Vector RAG**, **Google Gemini 3.5 Flash-Lite**, **Multilingual Hinglish/Marathi Review Support**, and **SQLite Persistence**.

## Key Features
- **Multilingual Aspect & Urgency Classification:** Detects service_speed, hygiene, product_quality, pricing, and staff_behavior across English, Marathi, and Hinglish reviews.
- **Live Brand Policy RAG (Qdrant):** Indexes custom brand voice and recovery voucher rules on the fly.
- **Language-Mirrored AI Replies & Escalation Alerts:** Generates polite public Google Maps replies in the reviewer's language alongside 1-click WhatsApp owner escalation alerts.
- **Executive KPI Dashboard & SQLite Persistence:** Tracks total reviews, average star rating, critical (1-2 star) counts, and downloadable CSV root-cause audits.

## Quickstart (Local)
```bash
pip install -r requirements.txt
streamlit run frontend/dashboard.py
```
