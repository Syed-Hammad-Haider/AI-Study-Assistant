"""Turn exceptions from the AI service into messages a student can act on.

Raw exception text can leak API details and means nothing to the user, so routes
log the real error and show one of these instead.
"""
import openai

RATE_LIMIT = "The AI is busy, please try again in a minute."
OFFLINE = "Couldn't reach the AI service. Check your internet connection and try again."
BAD_KEY = "The AI service rejected the API key. Check GROQ_API_KEY in your .env file."
NO_KEY = "No AI key is set up yet. Add GROQ_API_KEY to your .env file, then restart the app."
BAD_MODEL = "The AI model in your settings isn't available. Check LLM_MODEL in your .env file."
SERVER_DOWN = "The AI service is having trouble right now. Please try again in a minute."
GENERIC = "Something went wrong while talking to the AI. Please try again."

# study/ raises RuntimeError with messages that are already written for the user.
_SAFE_PREFIXES = ("The AI returned",)


def friendly_message(exc):
    if isinstance(exc, openai.RateLimitError):
        return RATE_LIMIT
    if isinstance(exc, openai.APIConnectionError):          # includes timeouts
        return OFFLINE
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return BAD_KEY
    if isinstance(exc, openai.NotFoundError):
        return BAD_MODEL
    if isinstance(exc, openai.APIStatusError) and exc.status_code >= 500:
        return SERVER_DOWN
    if isinstance(exc, RuntimeError):
        text = str(exc)
        if "GROQ_API_KEY" in text:
            return NO_KEY
        if text.startswith(_SAFE_PREFIXES):
            return text
    return GENERIC
