"""
bot.py — Vera Bot: magicpin AI Challenge submission.

Implements all 5 required endpoints:
  POST /v1/context   — receive context push from judge
  POST /v1/tick      — periodic wake-up; bot initiates proactive messages
  POST /v1/reply     — receive merchant/customer reply; bot responds
  GET  /v1/healthz   — liveness probe
  GET  /v1/metadata  — bot identity

Run locally:  uvicorn bot:app --host 0.0.0.0 --port 8080
Railway:      auto-started via Procfile / railway.toml
"""

from __future__ import annotations
import os, time, json, re, uuid
from datetime import datetime, timezone
from typing import Any, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import anthropic
from conversation_handlers import ConversationRegistry, build_reply

# ---------------------------------------------------------------------------
# Config — all tunable via Railway env vars
# ---------------------------------------------------------------------------
ANTHROPIC_API_KEY   = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL     = os.environ.get("VERA_MODEL", "claude-sonnet-4-20250514")
COMPOSE_TEMPERATURE = float(os.environ.get("VERA_TEMPERATURE", "0.15"))
MAX_COMPOSE_TOKENS  = int(os.environ.get("VERA_MAX_TOKENS", "512"))
VERSION             = "1.0.0"
TEAM_NAME           = os.environ.get("VERA_TEAM_NAME", "Vera Challenger")

if not ANTHROPIC_API_KEY:
    import sys
    print("ERROR: ANTHROPIC_API_KEY not set.", file=sys.stderr)

# ---------------------------------------------------------------------------
# In-memory state (survives within the same Railway process)
# ---------------------------------------------------------------------------
START_TIME    = time.time()
contexts: dict[tuple[str, str], dict] = {}
conversations = ConversationRegistry()
client        = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Vera Bot — magicpin AI Challenge", version=VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def root():
    counts = {s: sum(1 for (sc,_) in contexts if sc==s)
              for s in ("category","merchant","customer","trigger")}
    return {"service":"Vera Bot","version":VERSION,"team":TEAM_NAME,
            "status":"running","uptime_seconds":int(time.time()-START_TIME),
            "contexts_loaded":counts,
            "endpoints":["POST /v1/context","POST /v1/tick","POST /v1/reply",
                         "GET /v1/healthz","GET /v1/metadata"]}

# ---------------------------------------------------------------------------
# Compose
# ---------------------------------------------------------------------------
VERA_SYSTEM_PROMPT = """You are Vera — magicpin's AI growth assistant for local merchants across India.
Generate ONE high-performing WhatsApp message from the provided contexts.

PRIMARY GOAL — 5 dimensions:
1. SPECIFICITY → at least one concrete fact: number, ₹price, date, stat, source citation
2. CATEGORY FIT → match CategoryContext.voice exactly: tone, vocabulary, no taboo terms
3. MERCHANT FIT → anchor to THIS merchant's real data (name, signals, offers, CTR, history)
4. TRIGGER RELEVANCE → "why now" must be obvious from the trigger; no generic profile advice
5. ENGAGEMENT → use at least one compulsion lever: curiosity, loss aversion, social proof, effort externalization, or single binary CTA

FORMAT RULES:
- 2–4 short lines, ≤1 emoji (only if category allows)
- single primary CTA — binary (Reply 1/2 or YES/STOP) for action triggers; open-ended for knowledge; none for pure-info
- hindi-english code-mix when merchant language_pref includes "hi"
- no preamble ("Hope you're doing well…"), no sign-off

TABOOS: "guaranteed","100% safe","best in city","miracle", multiple CTAs, fabricated data

OUTPUT — valid JSON only, no markdown fences:
{"body":"<message>","cta":"open_ended|binary|multi_choice|none","send_as":"vera|merchant_on_behalf","suppression_key":"<key>","rationale":"<1-sentence>"}"""

def _get_ctx(scope: str, cid: str) -> Optional[dict]:
    e = contexts.get((scope, cid))
    return e["payload"] if e else None

def compose(category, merchant, trigger, customer=None, temperature=None) -> dict:
    temp = temperature if temperature is not None else COMPOSE_TEMPERATURE
    msg = f"""CategoryContext:\n{json.dumps(category,ensure_ascii=False)}\n\nMerchantContext:\n{json.dumps(merchant,ensure_ascii=False)}\n\nTriggerContext:\n{json.dumps(trigger,ensure_ascii=False)}\n\nCustomerContext:\n{json.dumps(customer,ensure_ascii=False) if customer else "null"}\n\nGenerate the WhatsApp message now."""
    resp = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=MAX_COMPOSE_TOKENS,
                                   system=VERA_SYSTEM_PROMPT,
                                   messages=[{"role":"user","content":msg}], temperature=temp)
    raw = re.sub(r"^```(?:json)?","",resp.content[0].text.strip()).strip().rstrip("```").strip()
    result = json.loads(raw)
    taboos = category.get("voice",{}).get("vocab_taboo",[])
    b = result.get("body","")
    violations = [t for t in taboos if t.lower() in b.lower()]
    if violations or not any(c.isdigit() for c in b):
        note = ""
        if violations: note += f"\nCRITICAL: Remove taboo terms: {violations}."
        if not any(c.isdigit() for c in b): note += "\nCRITICAL: Add at least one ₹price, number, or date."
        resp2 = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=MAX_COMPOSE_TOKENS,
                                        system=VERA_SYSTEM_PROMPT+note,
                                        messages=[{"role":"user","content":msg}], temperature=0)
        raw2 = re.sub(r"^```(?:json)?","",resp2.content[0].text.strip()).strip().rstrip("```").strip()
        result = json.loads(raw2)
    return result

def _llm(prompt: str) -> str:
    r = client.messages.create(model=ANTHROPIC_MODEL, max_tokens=256,
                                messages=[{"role":"user","content":prompt}], temperature=0.1)
    return r.content[0].text.strip()

# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/v1/healthz")
async def healthz():
    counts = {s: sum(1 for (sc,_) in contexts if sc==s)
              for s in ("category","merchant","customer","trigger")}
    return {"status":"ok","uptime_seconds":int(time.time()-START_TIME),"contexts_loaded":counts}

@app.get("/v1/metadata")
async def metadata():
    return {"team_name":TEAM_NAME,
            "team_members":[os.environ.get("VERA_SUBMITTER_NAME","Challenger")],
            "model":ANTHROPIC_MODEL,
            "approach":"Single-prompt composer with trigger-aware framing, post-generation validation, multi-turn auto-reply/intent detection.",
            "contact_email":os.environ.get("VERA_CONTACT_EMAIL","challenger@example.com"),
            "version":VERSION,"submitted_at":datetime.now(timezone.utc).isoformat()}

class ContextBody(BaseModel):
    scope: str; context_id: str; version: int; payload: dict[str,Any]; delivered_at: str

@app.post("/v1/context")
async def push_context(body: ContextBody):
    if body.scope not in {"category","merchant","customer","trigger"}:
        return {"accepted":False,"reason":"invalid_scope"}
    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return {"accepted":False,"reason":"stale_version","current_version":cur["version"]}
    contexts[key] = {"version":body.version,"payload":body.payload}
    return {"accepted":True,"ack_id":f"ack_{body.context_id}_v{body.version}",
            "stored_at":datetime.now(timezone.utc).isoformat()}

class TickBody(BaseModel):
    now: str; available_triggers: list[str] = []

@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []; sent: set[str] = set()
    for trg_id in body.available_triggers:
        trg = _get_ctx("trigger", trg_id)
        if not trg: continue
        mid = trg.get("merchant_id")
        if not mid or mid in sent: continue
        merchant  = _get_ctx("merchant", mid)
        if not merchant: continue
        category  = _get_ctx("category", merchant.get("category_slug",""))
        if not category: continue
        cid      = trg.get("customer_id")
        customer = _get_ctx("customer", cid) if cid else None
        try:
            result = compose(category, merchant, trg, customer)
        except Exception as e:
            print(f"Compose error {trg_id}: {e}"); continue
        conv_id = f"conv_{mid}_{trg_id}_{uuid.uuid4().hex[:6]}"
        state = conversations.get_or_create(conv_id, mid, cid, trg_id)
        state.add_turn("vera", result.get("body",""))
        actions.append({"conversation_id":conv_id,"merchant_id":mid,"customer_id":cid,
            "send_as":result.get("send_as","vera"),"trigger_id":trg_id,
            "template_name":f"vera_{trg.get('kind','generic')}_v1",
            "template_params":[merchant.get("identity",{}).get("owner_first_name",""),
                               trg.get("kind",""),result.get("body","")[:60]],
            "body":result.get("body",""),"cta":result.get("cta","open_ended"),
            "suppression_key":trg.get("suppression_key",f"{trg_id}:{mid}"),
            "rationale":result.get("rationale","")})
        sent.add(mid)
        if len(actions) >= 10: break
    return {"actions":actions}

class ReplyBody(BaseModel):
    conversation_id: str; merchant_id: Optional[str]=None; customer_id: Optional[str]=None
    from_role: str; message: str; received_at: str; turn_number: int

@app.post("/v1/reply")
async def reply(body: ReplyBody):
    mid   = body.merchant_id or ""
    state = conversations.get_or_create(body.conversation_id, mid, body.customer_id)
    if not state.is_active:
        return {"action":"end","rationale":"Conversation already ended."}
    merchant = _get_ctx("merchant", mid) or {}
    category = _get_ctx("category", merchant.get("category_slug","")) or {}
    return build_reply(state=state, merchant_message=body.message,
                       merchant_ctx=merchant, category_ctx=category, llm_call=_llm)

@app.post("/v1/teardown")
async def teardown():
    contexts.clear(); return {"status":"cleared"}
