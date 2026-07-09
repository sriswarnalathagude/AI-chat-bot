# Multi-LLM Chatbot (Streamlit)

A single Streamlit app that lets you chat with **Google Gemini 2.5 Flash**,
**OpenAI ChatGPT**, or **any model on OpenRouter** — with image and audio
upload support — from one interface.

## Features
- **Sidebar model picker**: switch between Gemini, OpenAI, and OpenRouter.
  Each keeps its own separate chat history.
- **Per-provider model selection**: pick the exact OpenAI model, or any
  OpenRouter model (dropdown of popular ones, plus a custom text field).
- **Chat interface**: standard chat bubbles with a text input at the bottom.
- **Image upload**: attach an image to any message; Gemini and OpenAI
  (gpt-4o family) and vision-capable OpenRouter models can see it.
- **Audio upload**:
  - Gemini accepts audio natively (sent straight to the model).
  - OpenAI / OpenRouter don't accept raw audio in chat, so the app
    transcribes it first using OpenAI Whisper (requires an OpenAI key even
    if you're chatting with OpenRouter) and sends the transcript as text.
- **API keys entered in the UI**: kept only in the browser session, never
  written to disk.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

## 2. Run the app

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501`.

## 3. Add your API keys

In the sidebar, select a provider and paste in its API key:

| Provider | Where to get a key |
|---|---|
| Google Gemini | https://aistudio.google.com/apikey |
| OpenAI | https://platform.openai.com/api-keys |
| OpenRouter | https://openrouter.ai/keys |

> Tip: audio uploads sent to OpenAI or OpenRouter are transcribed with
> OpenAI Whisper, so keep an OpenAI key handy even if your main chat
> provider is OpenRouter.

## 4. (Optional) Pre-fill keys via Streamlit secrets

Instead of typing keys every session, you can create
`.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "..."
OPENAI_API_KEY = "..."
OPENROUTER_API_KEY = "..."
```

and modify `app.py`'s session-state init to default from
`st.secrets.get(...)` — this is left out by default so the app works
out-of-the-box without any secrets file, and so keys aren't accidentally
committed to source control.

## Project structure

```
multi-chatbot-app/
├── app.py                  # Streamlit UI (sidebar + chat)
├── clients.py               # Provider-specific API call logic
├── requirements.txt
├── .streamlit/config.toml   # Theme
└── README.md
```

## Notes / things you may want to extend
- Chat history is kept in memory only (`st.session_state`); it resets on
  page refresh. Add a database or file save if you need persistence.
- Vision support on OpenRouter depends on the specific model you pick —
  not all OpenRouter models accept images.
- For production use, don't let users paste raw API keys into a public
  deployment; instead load keys server-side via environment variables or
  `st.secrets`.
