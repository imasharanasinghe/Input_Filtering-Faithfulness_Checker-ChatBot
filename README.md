# VeritasRAG

VeritasRAG is a Python retrieval-augmented generation (RAG) chatbot prototype that combines input safety checks, knowledge-base-grounded responses, and answer faithfulness verification.

## What it does

- **Filters user input** with a reusable guardrail that normalizes text, detects sensitive or suspicious content, and returns a structured allow, warn, or block result. Optional local classifiers and semantic matching can be configured.
- **Grounds responses in a knowledge base** by selecting relevant sections from the sample IT helpdesk content. The chatbot can ask a clarifying question when a request is ambiguous.
- **Checks answer faithfulness** by comparing generated claims with source material and returning a structured verdict, including grounded and unsupported claims.
- **Provides a Streamlit demo** that connects the input filter, sample knowledge base, Groq-powered chat, and faithfulness checker.

The guardrail modules are also designed to be integrated separately. This project is a prototype, not a guarantee that every unsafe input or unsupported answer will be detected.

## Project layout

```text
input_filtering/          Reusable input safety guardrail
faithfulness_guardrail/   Reusable answer faithfulness checker
chatbot/                  Streamlit demonstration app
knowledge_base/           Sample content used by the chatbot
Docs/                     Architecture and deployment documentation
download_models.py        Optional local model download helper
requirements.txt          Python dependencies
.env.example              Safe environment-variable template
```

## Quick start

The chatbot requires a Groq API key. Create one at [Groq Console](https://console.groq.com/keys) and keep it private.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env`, replace the placeholder value for `GROQ_API_KEY` with your key, then start the app:

```powershell
streamlit run chatbot/chat_app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Add your Groq key to `.env`, then run:

```bash
streamlit run chatbot/chat_app.py
```

The app loads `.env` when it starts. Restart Streamlit after changing the key. Never commit `.env` or paste an API key into an issue, pull request, or chat.

## Optional local models

The chatbot's default input-filter configuration does not enable the Hugging Face classifiers. To download the optional local models used by configurable guardrail settings, run:

```bash
python download_models.py
```

This downloads model files and may require substantial disk space and network bandwidth.

## Documentation

- [Architecture](Docs/VeritasRAG_Architecture.pdf)
- [Deployment guide](Docs/VeritasRAG_Deployment_Guide.pdf)
- [Plain-language theory guide](Docs/VeritasRAG_Theory_Guide_Plain_Language.pdf)
- [Test cases: Version 1](Docs/VeritasRAG_Test_Cases_V1.pdf)
- [Test cases: Version 2](Docs/VeritasRAG_Test_Cases_V2.pdf)
- [Test cases: Version 3](Docs/VeritasRAG_Test_Cases_V3.pdf)

## Configuration and security

- Copy `.env.example` to `.env` and set `GROQ_API_KEY` locally.
- `.env`, virtual environments, and Streamlit secrets are excluded by `.gitignore`.
- If a key is exposed, revoke it with Groq and create a replacement.
- Do not use this prototype as the only security or moderation layer in a production system.

## Limitations

- The demo uses a small sample knowledge base; its answers are limited by the content provided.
- Chat generation and some faithfulness checks require a working Groq API key and network access.
- Optional local classifiers may need separate model downloads and configuration.
- Safety filtering and faithfulness checks can produce false positives or miss issues; evaluate them against your own use cases before deployment.

## License

No license is included. Add a license if you want to grant others permission to reuse or modify this project.

## GitHub repository description

> A Python RAG chatbot combining configurable input safety filtering, knowledge-base-grounded responses, and LLM-assisted faithfulness checks.

