"""Central configuration for BizMind AI.

Keep model names and other shared constants here so they can be changed in
exactly one place.
"""

import os

# Groq chat model used by the agent, the insight generator and the translator.
#
# `openai/gpt-oss-120b` is a currently-available Groq production model with
# strong tool-calling support, which the ReAct agent relies on. Override at
# runtime with the GROQ_MODEL environment variable if needed.
GROQ_MODEL: str = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
