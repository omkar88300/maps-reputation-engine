# Google Maps Review & Local Reputation Growth Engine

An end-to-end **ML + RAG + GenAI** reputation management platform that classifies incoming Google Maps customer reviews by operational aspect and urgency, drafts brand-aligned SEO replies using **RAG**, alerts business owners on high-urgency complaints, and generates monthly root-cause analytics.

## Architecture & Tech Stack
- **ML Aspect & Urgency Classifier:** Fine-tuned `DistilBERT` (`PyTorch` / `Hugging Face Transformers`) detecting `service_speed`, `staff_behavior`, `product_quality`, `pricing`, and `hygiene`.
- **Brand Policy RAG:** `Qdrant` vector database + `all-MiniLM-L6-v2` embeddings indexing business menus, brand voice rules, and recovery offers.
- **GenAI Structured Synthesis:** `Groq` (`Llama-3.3-70B`) with `Pydantic` JSON validation for public SEO replies and owner WhatsApp alerts.
- **Backend & UI:** `FastAPI` REST API + `Streamlit` interactive responder & CSV root-cause audit dashboard.
- **CI/CD & Guardrails:** `GitHub Actions` running automated `pytest` API schema and tone/toxicity guardrail tests on every push.

## Quickstart (Local)
1. Clone the repository: `git clone [https://github.com/omkarbhisade16/maps-reputation-engine.git](https://github.com/omkarbhisade16/maps-reputation-engine.git)`
2. Create and activate a virtual environment: `python -m venv venv` then `venv\Scripts\activate`
3. Install dependencies: `pip install -r requirements.txt`
4. Add `GEMINI_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY` to a `.env` file
5. Run the dashboard: `$env:PYTHONPATH="."; streamlit run frontend/dashboard.py`
