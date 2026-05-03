"""
conversation_handlers.py — Multi-turn reply logic for Vera bot.

Handles:
  - Auto-reply detection (WhatsApp Business canned replies)
  - Intent transition (merchant says "yes" / "go ahead" → action mode)
  - Hostile / not-interested detection → graceful exit
  - Language continuity (match the language the merchant just used)
  - State tracking per conversation
"""

from __future__ import annotations

import re
import json
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Auto-reply detection
# ---------------------------------------------------------------------------

AUTO_REPLY_PHRASES = [
    "aapki jaankari ke liye bahut-bahut shukriya",
    "thank you for contacting",
    "i am an automated",
    "this is an automated",
    "main ek automated",
    "hamari team tak pahuncha deti hoon",
    "your message has been received",
    "we will get back to you",
    "hum jald hi aapko contact karenge",
    "our team will respond",
    "for immediate assistance",
    "kindly note that this is",
    "please be informed that",
    "auto-reply",
    "autoreply",
]

HOSTILE_PHRASES = [
    "stop messaging",
    "don't message",
    "mat bhejo",
    "band karo",
    "unsubscribe",
    "opt out",
    "remove me",
    "not interested",
    "koi interest nahi",
    "spam",
    "bakwaas",
    "irritating",
    "disturb mat karo",
]

POSITIVE_INTENT_PHRASES = [
    "yes", "haan", "ha", "ok", "okay", "sure", "go ahead", "go for it",
    "karo", "kar do", "theek hai", "chalega", "chalo", "let's do it",
    "please do", "yes please", "bilkul", "zaroor", "please proceed",
    "please send", "share karo", "bhejo", "send it", "send me",
    "draft karo", "draft it", "confirm", "confirmed", "agreed",
    "sounds good", "great", "perfect", "done", "do it",
]

WAIT_PHRASES = [
    "wait", "ruko", "later", "baad mein", "not now", "abhi nahi",
    "will check", "dekhunga", "dekhungi", "busy", "call back",
    "thoda time", "some time",
]


def is_auto_reply(message: str) -> bool:
    """Return True if the message looks like a WhatsApp Business auto-reply."""
    msg = message.lower().strip()
    for phrase in AUTO_REPLY_PHRASES:
        if phrase in msg:
            return True
    # Heuristic: formal third-person reference to "our team" with no merchant context
    if re.search(r"\b(our team|hamari team)\b", msg) and len(msg) < 200:
        return True
    return False


def is_hostile(message: str) -> bool:
    """Return True if the merchant is signalling not-interested or hostile."""
    msg = message.lower().strip()
    return any(phrase in msg for phrase in HOSTILE_PHRASES)


def has_positive_intent(message: str) -> bool:
    """Return True if the merchant is accepting / committing to an action."""
    msg = message.lower().strip()
    # Short affirmative
    if msg in {"yes", "ok", "okay", "haan", "ha", "sure", "karo", "theek hai", "bilkul"}:
        return True
    return any(phrase in msg for phrase in POSITIVE_INTENT_PHRASES)


def wants_to_wait(message: str) -> bool:
    """Return True if the merchant wants more time."""
    msg = message.lower().strip()
    return any(phrase in msg for phrase in WAIT_PHRASES)


# ---------------------------------------------------------------------------
# Conversation state
# ---------------------------------------------------------------------------

@dataclass
class ConversationState:
    conversation_id: str
    merchant_id: str
    customer_id: Optional[str] = None
    trigger_id: Optional[str] = None
    turn_number: int = 0
    is_active: bool = True
    mode: str = "pitch"            # "pitch" | "action" | "waiting" | "ended"
    auto_reply_count: int = 0      # consecutive auto-reply detections
    last_bot_body: str = ""        # for anti-repetition check
    turns: list = field(default_factory=list)  # full turn log

    def add_turn(self, from_role: str, body: str):
        self.turns.append({"turn": self.turn_number, "from": from_role, "body": body})
        self.turn_number += 1


# ---------------------------------------------------------------------------
# Reply composer (calls your LLM)
# ---------------------------------------------------------------------------

def build_reply_prompt(
    state: ConversationState,
    merchant_message: str,
    merchant_ctx: dict,
    category_ctx: dict,
    intent_type: str,
) -> str:
    name = merchant_ctx.get("identity", {}).get("owner_first_name", "")
    category = category_ctx.get("display_name", "")
    history_lines = "\n".join(
        f"[{t['from'].upper()}] {t['body']}" for t in state.turns[-6:]
    )

    intent_instructions = {
        "accept": (
            "The merchant has ACCEPTED or said YES. Switch IMMEDIATELY to ACTION MODE. "
            "Do not ask more qualifying questions. Draft or deliver what you promised. "
            "One sentence confirming + the deliverable or the next concrete step."
        ),
        "hostile": (
            "The merchant has signalled they are NOT interested or finds this intrusive. "
            "Respond with a single graceful exit message: acknowledge, apologise briefly, "
            "offer to stop, and close warmly. No sales pitch."
        ),
        "auto_reply": (
            "This is a WhatsApp Business AUTO-REPLY, not a real merchant message. "
            "Acknowledge gently that you'll wait for the real owner/manager to respond. "
            "One line only. Do not continue the sales narrative."
        ),
        "wait": (
            "The merchant wants more time. Respect that. Reply with one short "
            "acknowledgement and specify when you'll follow up (suggest 30 min or next day). "
            "No pitch."
        ),
        "question": (
            "The merchant has asked a genuine question. Answer it concisely and specifically "
            "using only data that is in the contexts provided. Do not invent data. "
            "End with a single low-friction CTA."
        ),
        "neutral": (
            "Continue the conversation naturally. Advance the narrative — don't repeat "
            "what was already said. Use one new data point or offer from the context."
        ),
    }

    instructions = intent_instructions.get(intent_type, intent_instructions["neutral"])

    return f"""You are Vera, magicpin's merchant AI assistant, continuing a WhatsApp conversation.

MERCHANT: {name} ({category})
CONVERSATION SO FAR:
{history_lines}
MERCHANT JUST SAID: "{merchant_message}"

INSTRUCTION: {instructions}

RULES:
- 1-3 lines maximum
- Match the language of the merchant's last message (hi-en mix if they used Hindi)
- No preamble ("Sure!", "Of course!") — start with substance
- Single CTA if needed; no CTA for graceful exits
- Never repeat the previous bot message verbatim
- Output ONLY the reply body, no JSON wrapper"""


def classify_intent(message: str, state: ConversationState) -> str:
    """Classify the merchant's reply intent."""
    if is_auto_reply(message):
        state.auto_reply_count += 1
        if state.auto_reply_count >= 2:
            return "end_auto_reply"
        return "auto_reply"
    if is_hostile(message):
        return "hostile"
    if has_positive_intent(message):
        return "accept"
    if wants_to_wait(message):
        return "wait"
    # Check if it's a question
    if "?" in message or any(w in message.lower() for w in ["kya", "how", "what", "when", "why", "kitna", "kaise"]):
        return "question"
    return "neutral"


def build_reply(
    state: ConversationState,
    merchant_message: str,
    merchant_ctx: dict,
    category_ctx: dict,
    llm_call,          # callable(prompt: str) -> str
) -> dict:
    """
    Main entry point for multi-turn reply generation.

    Returns a dict matching /v1/reply response schema:
      {"action": "send"|"wait"|"end", "body": str, "rationale": str, ...}
    """
    state.add_turn("merchant", merchant_message)
    intent = classify_intent(merchant_message, state)

    # Hard exits — no LLM call needed
    if intent == "hostile":
        state.mode = "ended"
        state.is_active = False
        return {
            "action": "end",
            "rationale": "Merchant signalled not-interested; graceful exit to preserve relationship.",
        }

    if intent == "end_auto_reply":
        state.mode = "ended"
        state.is_active = False
        return {
            "action": "end",
            "rationale": "Three consecutive auto-replies detected; ending to avoid spam perception.",
        }

    if intent == "wait":
        state.mode = "waiting"
        return {
            "action": "wait",
            "wait_seconds": 1800,  # 30 min
            "rationale": "Merchant asked for time; backing off 30 minutes.",
        }

    if intent == "accept":
        state.mode = "action"

    # Generate reply via LLM
    prompt = build_reply_prompt(state, merchant_message, merchant_ctx, category_ctx, intent)
    body = llm_call(prompt).strip()

    # Anti-repetition guard
    if body == state.last_bot_body:
        # Ask a distinct question as fallback
        name = merchant_ctx.get("identity", {}).get("owner_first_name", "")
        body = f"{name}, ek quick question — is hafte sabse zyada kaunsa service/product inquiry aa raha hai aapke paas?"

    state.last_bot_body = body
    state.add_turn("vera", body)

    cta_type = "binary" if intent == "accept" else "open_ended"

    return {
        "action": "send",
        "body": body,
        "cta": cta_type,
        "rationale": f"Intent classified as '{intent}'; mode now '{state.mode}'. Advanced conversation without repeating prior message.",
    }


# ---------------------------------------------------------------------------
# Conversation registry helper
# ---------------------------------------------------------------------------

class ConversationRegistry:
    """Simple in-memory registry of active conversations."""

    def __init__(self):
        self._store: dict[str, ConversationState] = {}

    def get_or_create(
        self,
        conversation_id: str,
        merchant_id: str,
        customer_id: Optional[str] = None,
        trigger_id: Optional[str] = None,
    ) -> ConversationState:
        if conversation_id not in self._store:
            self._store[conversation_id] = ConversationState(
                conversation_id=conversation_id,
                merchant_id=merchant_id,
                customer_id=customer_id,
                trigger_id=trigger_id,
            )
        return self._store[conversation_id]

    def get(self, conversation_id: str) -> Optional[ConversationState]:
        return self._store.get(conversation_id)

    def end(self, conversation_id: str):
        state = self._store.get(conversation_id)
        if state:
            state.is_active = False
            state.mode = "ended"

    def active_count(self) -> int:
        return sum(1 for s in self._store.values() if s.is_active)
