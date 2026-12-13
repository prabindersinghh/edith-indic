"""EDITH-Tiny: the fixed action contract.

EDITH-Tiny turns one spoken request (English or Hinglish, straight from speech recognition,
with its mistakes) into exactly one JSON action. It does not chat and does not reason at
length: it routes. The app runs the action, and Apple Intelligence does the talking.

A small fixed contract is what lets a 270M model be both instant and near-perfect. Dates
and times are emitted as simple normalised tokens ("tomorrow", "17:30"), and the app turns
them into real dates with deterministic code, so the model never has to do calendar math.
"""

TOOLS = {
    "web_search":     {"query": "what to look up"},
    "calendar_read":  {"day": "today|tomorrow|day_after|week"},
    "calendar_add":   {"title": "str", "day": "today|tomorrow|day_after|monday..sunday",
                       "time": "HH:MM 24h", "duration_min": "int"},
    "reminder_add":   {"title": "str", "day": "''|today|tomorrow|day_after|monday..sunday",
                       "time": "'' or HH:MM 24h"},
    "gmail_search":   {"query": "gmail search string"},
    "email_draft":    {"to": "name or address", "subject": "str", "body": "str"},
    "drive_search":   {"query": "str"},
    "memory_search":  {"query": "str"},
    "music":          {"action": "play|pause|next|previous"},
    "call_assistant": {"who": "claude|chatgpt|meta"},
    "whisper":        {},
    "bookmark":       {},
    "briefing":       {},
    "sleep":          {},
    "stop":           {},
    "chat":           {},                    # nothing to do: Apple Intelligence just talks
    "clarify":        {"missing": "time|recipient|title|query"},
}

# Changes something outside the phone: EDITH asks for a nod (yes) or shake (no) first.
NEEDS_NOD = {"email_draft", "calendar_add"}

INSTRUCTION = "EDITH action. Reply with one JSON action only."


def prompt(utterance: str) -> str:
    """The exact text the model sees. Kept tiny so it answers fast."""
    return f"{INSTRUCTION}\nUser: {utterance}"
