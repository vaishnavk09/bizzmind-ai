"""Translation utilities for BizMind AI.

Uses the same Groq model as the agent to translate arbitrary business text
between English and Hindi, preserving numbers, the ₹ symbol, markdown and the
"→ Action:" convention used throughout the app.
"""

import os
import logging
from functools import lru_cache

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from pipeline.config import GROQ_MODEL

logger = logging.getLogger(__name__)

# Normalise the many ways callers refer to a language to an ISO-ish code.
_LANG_CODE = {
    "en": "en", "english": "en", "eng": "en",
    "hi": "hi", "hindi": "hi", "हिंदी": "hi", "हिन्दी": "hi",
}

_LANG_NAME = {"en": "English", "hi": "Hindi"}


def normalize_lang(lang: str) -> str:
    """Maps a free-form language label to 'en' or 'hi'. Defaults to 'en'."""
    if not lang:
        return "en"
    return _LANG_CODE.get(lang.strip().lower(), "en")


@lru_cache(maxsize=1)
def _get_llm() -> ChatGroq:
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key or api_key == "your_groq_api_key_here":
        logger.warning("GROQ_API_KEY not set — translation will not work.")
    return ChatGroq(model=GROQ_MODEL, temperature=0, api_key=api_key)


def translate(text: str, target_lang: str = "en") -> str:
    """Translate ``text`` into the target language ('en' or 'hi').

    Returns the original text unchanged when the target is English or when the
    input is empty, so callers can wrap any string unconditionally.
    """
    if not text or not text.strip():
        return text

    target = normalize_lang(target_lang)
    if target == "en":
        return text

    target_name = _LANG_NAME[target]
    system = (
        f"You are a professional translator for a business analytics app used by "
        f"small shop owners in India. Translate the user's message into {target_name}.\n"
        "Rules:\n"
        "- Keep all numbers, dates, percentages and the ₹ currency symbol exactly as they are.\n"
        "- Preserve markdown formatting (bold, lists, code) and any '→ Action:' prefix.\n"
        "- Keep product names, customer IDs (e.g. CUST044) and payment modes (UPI, Cash) untranslated.\n"
        "- Return only the translation, with no preamble or explanation."
    )

    try:
        resp = _get_llm().invoke(
            [SystemMessage(content=system), HumanMessage(content=text)]
        )
        return (resp.content or text).strip()
    except Exception as exc:  # pragma: no cover - network/credential failures
        logger.error("Translation failed: %s", exc)
        return text
