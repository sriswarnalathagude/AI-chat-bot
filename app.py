"""
Multi-LLM Chatbot — Streamlit App
----------------------------------
Left sidebar: pick a provider/model + enter its API key.
Right side: chat interface (text, image upload, audio upload) for the
currently selected model. Each provider keeps its own separate chat history.

Run with:
    streamlit run app.py
"""

import streamlit as st

from clients import (
    query_gemini,
    query_openai,
    query_openrouter,
    transcribe_audio_openai,
    guess_mime,
)

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Multi-LLM Chatbot",
    page_icon="🤖",
    layout="wide",
)

PROVIDERS = {
    "Google Gemini 2.5 Flash": "gemini",
    "OpenAI ChatGPT": "openai",
    "OpenRouter": "openrouter",
}

OPENAI_MODELS = ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]

OPENROUTER_MODELS = [
    "openai/gpt-4o-mini",
    "anthropic/claude-3.5-sonnet",
    "google/gemini-2.0-flash-exp:free",
    "meta-llama/llama-3.3-70b-instruct",
    "mistralai/mistral-large",
    "deepseek/deepseek-chat",
    "Custom (type below)",
]

# --------------------------------------------------------------------------- #
# Session state initialization
# --------------------------------------------------------------------------- #
if "messages" not in st.session_state:
    st.session_state.messages = {v: [] for v in PROVIDERS.values()}

if "api_keys" not in st.session_state:
    # Pull defaults from .streamlit/secrets.toml if present, so keys don't
    # need to be re-typed each session. Falls back to empty strings if no
    # secrets file exists (e.g. on a fresh clone).
    st.session_state.api_keys = {
        "gemini": st.secrets.get("GEMINI_API_KEY", ""),
        "openai": st.secrets.get("OPENAI_API_KEY", ""),
        "openrouter": st.secrets.get("OPENROUTER_API_KEY", ""),
    }

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0  # bump this to reset file_uploader widgets

# --------------------------------------------------------------------------- #
# Sidebar — model / provider selection
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.title("🤖 Multi-Chatbot")
    st.caption("Choose a model, add its API key, and start chatting.")
    st.markdown("---")

    provider_label = st.radio("Model", list(PROVIDERS.keys()), key="provider_radio")
    provider_key = PROVIDERS[provider_label]

    st.markdown("---")
    st.subheader("🔑 API Key")
    st.session_state.api_keys[provider_key] = st.text_input(
        f"{provider_label} API key",
        type="password",
        value=st.session_state.api_keys[provider_key],
        key=f"key_input_{provider_key}",
    )

    st.markdown("---")
    st.subheader("⚙️ Model settings")
    if provider_key == "openai":
        model_name = st.selectbox("Model version", OPENAI_MODELS, key="openai_model")
    elif provider_key == "openrouter":
        chosen = st.selectbox("Model", OPENROUTER_MODELS, key="openrouter_model")
        if chosen == "Custom (type below)":
            model_name = st.text_input(
                "Custom OpenRouter model id",
                value="openai/gpt-4o-mini",
                key="openrouter_custom_model",
            )
        else:
            model_name = chosen
    else:
        model_name = "gemini-2.5-flash"
        st.text_input("Model", value=model_name, disabled=True)

    st.markdown("---")
    if st.button("🗑️ Clear this chat", use_container_width=True):
        st.session_state.messages[provider_key] = []
        st.session_state.uploader_key += 1
        st.rerun()

    st.markdown("---")
    with st.expander("Get an API key"):
        st.markdown(
            "- [Google Gemini](https://aistudio.google.com/apikey)\n"
            "- [OpenAI](https://platform.openai.com/api-keys)\n"
            "- [OpenRouter](https://openrouter.ai/keys)"
        )
    st.caption("Keys are kept only in this browser session — never saved to disk.")

# --------------------------------------------------------------------------- #
# Main area — chat interface for the selected provider
# --------------------------------------------------------------------------- #
st.title(f"💬 {provider_label}")

history = st.session_state.messages[provider_key]

chat_box = st.container()
with chat_box:
    for msg in history:
        with st.chat_message(msg["role"]):
            if msg.get("image"):
                st.image(msg["image"], width=280)
            if msg.get("audio_label"):
                st.caption(f"🎤 {msg['audio_label']}")
            if msg["content"]:
                st.markdown(msg["content"])

st.markdown("")

# --- Attachment row (image + audio) -----------------------------------------
col_img, col_aud = st.columns(2)
with col_img:
    uploaded_image = st.file_uploader(
        "📎 Attach an image (optional)",
        type=["png", "jpg", "jpeg", "webp", "gif"],
        key=f"img_uploader_{st.session_state.uploader_key}",
    )
with col_aud:
    uploaded_audio = st.file_uploader(
        "🎙️ Attach audio (optional)",
        type=["mp3", "wav", "m4a", "ogg", "webm"],
        key=f"aud_uploader_{st.session_state.uploader_key}",
    )

user_text = st.chat_input("Type your message and press Enter...")

# --------------------------------------------------------------------------- #
# Handle a new send
# --------------------------------------------------------------------------- #
if user_text is not None:
    api_key = st.session_state.api_keys[provider_key]
    if not api_key:
        st.error(f"Please enter your {provider_label} API key in the sidebar first.")
        st.stop()

    image_bytes, image_mime = None, None
    if uploaded_image is not None:
        image_bytes = uploaded_image.getvalue()
        image_mime = uploaded_image.type or guess_mime(uploaded_image.name, "image/png")

    audio_bytes, audio_mime, audio_label = None, None, None
    transcript_text = None
    if uploaded_audio is not None:
        audio_bytes = uploaded_audio.getvalue()
        audio_mime = uploaded_audio.type or guess_mime(uploaded_audio.name, "audio/mp3")
        audio_label = uploaded_audio.name

    # Build display content for the user's message bubble.
    display_text = user_text or ""

    # For OpenAI / OpenRouter, audio must be transcribed first since their
    # chat endpoints don't accept raw audio. Gemini accepts audio natively.
    if audio_bytes is not None and provider_key in ("openai", "openrouter"):
        whisper_key = st.session_state.api_keys["openai"]
        if not whisper_key:
            st.error(
                "Transcribing audio for this provider requires an OpenAI API key "
                "(used for Whisper transcription). Add one in the sidebar, or "
                "switch to Gemini, which accepts audio directly."
            )
            st.stop()
        with st.spinner("Transcribing audio..."):
            try:
                transcript_text = transcribe_audio_openai(whisper_key, audio_bytes, audio_label)
            except Exception as e:
                st.error(f"Audio transcription failed: {e}")
                st.stop()
        display_text = (display_text + "\n\n" + f"🎤 *Transcribed:* {transcript_text}").strip()

    # Save the user's turn to history and render it immediately.
    history.append(
        {
            "role": "user",
            "content": display_text,
            "image": image_bytes,
            "audio_label": audio_label,
        }
    )
    with chat_box:
        with st.chat_message("user"):
            if image_bytes:
                st.image(image_bytes, width=280)
            if audio_label:
                st.caption(f"🎤 {audio_label}")
            if display_text:
                st.markdown(display_text)

    # Call the selected provider.
    with chat_box:
        with st.chat_message("assistant"):
            with st.spinner(f"Asking {provider_label}..."):
                try:
                    prior_history = history[:-1]  # exclude the turn we just added
                    text_for_model = transcript_text or user_text or ""

                    if provider_key == "gemini":
                        reply = query_gemini(
                            api_key=api_key,
                            model_name=model_name,
                            history=prior_history,
                            user_text=text_for_model,
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                            audio_bytes=audio_bytes if not transcript_text else None,
                            audio_mime=audio_mime,
                        )
                    elif provider_key == "openai":
                        reply = query_openai(
                            api_key=api_key,
                            model_name=model_name,
                            history=prior_history,
                            user_text=text_for_model,
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                        )
                    else:  # openrouter
                        reply = query_openrouter(
                            api_key=api_key,
                            model_name=model_name,
                            history=prior_history,
                            user_text=text_for_model,
                            image_bytes=image_bytes,
                            image_mime=image_mime,
                        )

                    st.markdown(reply)
                    history.append({"role": "assistant", "content": reply})

                except Exception as e:
                    error_msg = f"⚠️ Error: {e}"
                    st.error(error_msg)
                    history.append({"role": "assistant", "content": error_msg})

    # Reset the uploaders so old attachments don't get resent on the next message.
    st.session_state.uploader_key += 1
    st.rerun()
