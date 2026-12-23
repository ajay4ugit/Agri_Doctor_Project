# Agri Doctor

Agri Doctor is a Streamlit app that demonstrates a two-agent crop-health workflow using IBM watsonx.ai:

1. The **Pathologist Agent** receives the uploaded plant image and returns a structured, preliminary assessment.
2. The **Extension Officer Agent** receives that report and prepares a farmer-friendly advisory.

The default model for both agents is `mistralai/mistral-small-3-1-24b-instruct-2503`. The Pathologist model must support image input in your watsonx.ai region and project. Model IDs are not shown in the UI; configure `WATSONX_VISION_MODEL_ID` and `WATSONX_ADVISORY_MODEL_ID` in the environment, or use `WATSONX_MODEL_ID` for both.

## Run locally

Use Python 3.10 or later.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app reads `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, and model settings from a local `.env` file when present. Credentials and model IDs are not entered through or displayed in the UI; configure them in `.env` or environment variables. `.env` is excluded from Git. The app exchanges the key for a short-lived IBM IAM token and does not include credentials in reports or output.

## Deploy to Streamlit Community Cloud

Connect the `main` branch of this repository in Streamlit Community Cloud. Use `streamlit_app.py` as the entrypoint for a new app. The `Agri_Doctor/app.py` compatibility entrypoint supports the existing deployment configuration.

In the app's **Settings → Secrets**, add the IBM values as root-level TOML keys:

```toml
WATSONX_API_KEY = "your IBM watsonx.ai API key"
WATSONX_PROJECT_ID = "your watsonx.ai project ID"
```

`WATSONX_URL` and model IDs are optional; the app has defaults for them. Never commit secrets or `.streamlit/secrets.toml` to Git.

## Safety notes

- Results are an AI-generated preliminary visual assessment, not a laboratory diagnosis.
- If the photo or findings are insufficient, the app asks for a clearer photo and recommends local expert help.
- Since local pesticide registrations and product labels are not available to the app, it does not name products or provide pesticide rates, doses, or mixing instructions.
- Follow local agricultural regulations and product labels; use the protective equipment specified on the label.
- Crop and region fields are length-limited and screened for common prompt-injection phrases, harmful requests, inappropriate language, and common email/phone patterns. This is heuristic screening, not comprehensive content moderation or PII detection.
- Images are validated, limited to 25 megapixels, resized, and re-encoded to remove metadata before they are sent to IBM. Avoid including faces, documents, phone numbers, or identifiable labels in crop photos.
- The Pathologist Agent response must be strict JSON with a fixed schema. The advisory must pass section, PII/secret, prompt-injection, harmful-content, and chemical-dose checks before it is shown or downloadable. A blocked response is not displayed.
- The endpoint is restricted to IBM watsonx.ai hosts; the project ID and model ID are validated. The app has no database, SQL interface, email capability, or arbitrary tool/function execution.
- A human acknowledgement is required before model calls. The built-in operational limit defaults to 10 assessment runs per hour across this app process (two model calls per run, with at most 1,900 generated tokens per run). Each request uses connect/read timeouts, and the 210-second workflow deadline is checked between stages. Set `WATSONX_MAX_DIAGNOSES_PER_HOUR` to an integer from 1 to 1000 to change the limit. The in-memory limit resets when the process restarts and is not a monetary budget; set separate billing alerts and quotas in IBM Cloud.
- A privacy-safe event trail is kept only in the active Streamlit session; it does not record prompts, images, API keys, or model text. The model's agricultural claims cannot be independently fact-checked by this app, so verify consequential advice with a local expert.

## App tabs and evaluation

The interface has separate **LLM AI Assistant**, **LLM Evaluation**, and **OWASP Agent Security** tabs. The Evaluation tab shows completion/error rates, handoff and guardrail outcomes, response latency, and IBM-reported token usage. Each completed run records operational metrics locally in `.agri_doctor/evaluation_metrics.sqlite3`; the store retains up to 1,000 runs and is excluded from Git. It stores run timestamps/status, per-agent outcomes and latency, available token counts, guardrail counts, short diagnosis labels, and optional human ratings—not prompts, uploaded images, full model responses, credentials, or the farmer's crop/region fields.

Classification accuracy, macro precision/recall/F1, and exact match are shown only after a human enters a verified reference diagnosis. Optional advisory ratings are also human-entered. These scores depend on the quality of those reviews; they are not independent laboratory validation. Metrics that this application cannot substantiate—such as RAG quality, time to first token, monetary cost, semantic similarity, ROUGE/BLEU, and comprehensive toxicity or bias measures—are explicitly marked unavailable or not applicable rather than estimated.

The OWASP Agent Security tab summarizes the safeguards implemented in this demo and their limitations. It is an implementation overview, not an OWASP certification or a substitute for a security assessment.
