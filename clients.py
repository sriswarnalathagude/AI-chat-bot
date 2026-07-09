"""
clients.py
----------
Provider-specific logic for talking to Google Gemini, OpenAI, and OpenRouter.

Each `query_*` function takes the conversation history (list of dicts with
role/content, already excluding the newest user turn), the newest user
message text, and optional raw image/audio bytes, and returns the model's
text reply as a string.

Keeping this logic isolated from app.py keeps the Streamlit UI code simple
and makes it easy to swap/extend providers later.
"""

import base64
import mimetypes
from typing import List, Dict, Optional


# --------------------------------------------------------------------------- #
# Google Gemini
# --------------------------------------------------------------------------- #
def query_gemini(
    api_key: str,
    model_name: str,
    history: List[Dict],
    user_text: str,
    image_bytes: Optional[bytes] = None,
    image_mime: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    audio_mime: Optional[str] = None,
) -> str:
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    # Convert our internal chat history into Gemini's expected format.
    gemini_history = []
    for m in history:
        role = "user" if m["role"] == "user" else "model"
        gemini_history.append({"role": role, "parts": [m["content"] or ""]})

    chat = model.start_chat(history=gemini_history)

    # Build the multimodal parts for this turn.
    parts = []
    if user_text:
        parts.append(user_text)
    if image_bytes:
        parts.append({"mime_type": image_mime or "image/png", "data": image_bytes})
    if audio_bytes:
        parts.append({"mime_type": audio_mime or "audio/mp3", "data": audio_bytes})

    if not parts:
        parts = [""]

    response = chat.send_message(parts)
    return response.text


# --------------------------------------------------------------------------- #
# OpenAI (also reused for OpenRouter, since OpenRouter is OpenAI-compatible)
# --------------------------------------------------------------------------- #
def _build_openai_style_messages(
    history: List[Dict],
    user_text: str,
    image_bytes: Optional[bytes] = None,
    image_mime: Optional[str] = None,
) -> List[Dict]:
    messages = []
    for m in history:
        messages.append({"role": m["role"], "content": m["content"] or ""})

    if image_bytes:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        mime = image_mime or "image/png"
        content = [
            {"type": "text", "text": user_text or "Describe this image."},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
        messages.append({"role": "user", "content": content})
    else:
        messages.append({"role": "user", "content": user_text or ""})

    return messages


def query_openai(
    api_key: str,
    model_name: str,
    history: List[Dict],
    user_text: str,
    image_bytes: Optional[bytes] = None,
    image_mime: Optional[str] = None,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    messages = _build_openai_style_messages(history, user_text, image_bytes, image_mime)

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=1024,
    )
    return response.choices[0].message.content


def query_openrouter(
    api_key: str,
    model_name: str,
    history: List[Dict],
    user_text: str,
    image_bytes: Optional[bytes] = None,
    image_mime: Optional[str] = None,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    messages = _build_openai_style_messages(history, user_text, image_bytes, image_mime)

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=1024,
        extra_headers={
            "HTTP-Referer": "https://streamlit.io",
            "X-Title": "Multi-LLM Chatbot",
        },
    )
    return response.choices[0].message.content


# --------------------------------------------------------------------------- #
# Audio transcription (OpenAI Whisper) — used as a universal fallback so that
# OpenAI and OpenRouter chats (which don't accept raw audio) can still work
# with voice input. Gemini can accept audio directly, so it skips this.
# --------------------------------------------------------------------------- #
def transcribe_audio_openai(api_key: str, audio_bytes: bytes, filename: str = "audio.mp3") -> str:
    from openai import OpenAI
    import io

    client = OpenAI(api_key=api_key)
    file_obj = io.BytesIO(audio_bytes)
    file_obj.name = filename  # the SDK reads the extension from this

    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=file_obj,
    )
    return transcript.text


def guess_mime(filename: str, default: str = "application/octet-stream") -> str:
    mime, _ = mimetypes.guess_type(filename)
    return mime or default
