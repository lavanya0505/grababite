import os
import re
import requests
from typing import Tuple 
from dotenv import load_dotenv
from openai import OpenAI
from retriever import retrieve_context
from namespace_router import detect_namespace  

load_dotenv()
client = OpenAI()

# Temporary in-memory session store
conversation_sessions = {}

# --------- Guardrail regexes and helpers ----------
API_KEY_RE = re.compile(
    r'(?i)(sk-[A-Za-z0-9\-_]{16,}|AKIA[0-9A-Z]{16,}|pi_[A-Za-z0-9\-_]{16,}|(?:openai|aws|pinecone|api)_?key[^:\s=]*[:=]?\s*[A-Za-z0-9\-_\.]{8,})'
)
URL_RE = re.compile(r'(https?://[^\s\)\]\}<>"]+)', flags=re.IGNORECASE)

def mask_api_like_strings(text: str) -> str:
    """Replace anything that looks like an API key with [REDACTED-SECRET]."""
    return API_KEY_RE.sub('[REDACTED-SECRET]', text)

def verify_url(url: str, timeout: float = 2.0) -> bool:
    """Quickly verify a URL is reachable (HEAD then GET fallback)."""
    url = url.rstrip('.,);]')
    try:
        resp = requests.head(url, allow_redirects=True, timeout=timeout)
        if 200 <= resp.status_code < 400:
            return True
        # fallback
        resp = requests.get(url, allow_redirects=True, timeout=timeout, stream=True)
        return 200 <= resp.status_code < 400
    except requests.RequestException:
        return False

def scrub_and_verify_output(raw_text: str) -> Tuple[str, bool]:
    """
    Mask API-like patterns and verify URLs.
    Returns (cleaned_text, had_unverified_url_flag).
    """
    text = mask_api_like_strings(raw_text)
    urls = URL_RE.findall(text)
    had_unverified = False
    for url in urls:
        ok = verify_url(url)
        if not ok:
            had_unverified = True
            text = text.replace(url, "\"I don't know the exact URL\"")
    # final mask pass
    text = API_KEY_RE.sub('[REDACTED-SECRET]', text)
    return text, had_unverified

import re

def format_connie_reply(raw_text: str) -> str:
    """
    Clean natural language output with NO steps, NO numbering, NO list formatting.
    Always returns a simple flowing paragraph.
    """
    # Remove escape sequences & markdown
    text = raw_text.replace("\\n", " ").replace("\n", " ")
    text = text.replace("**", "").replace("*", "").strip()
    text = re.sub(r'\s+', ' ', text)

    # Split into sentences just to clean spacing
    sentences = re.split(r'(?<=[.!?])\s+', text)
    cleaned = " ".join(s.strip() for s in sentences if s.strip())

    # Remove ANY step-like prefixes (1. 2. 3.)
    cleaned = re.sub(r'^\s*\d+\.\s*', '', cleaned)

    # One clean paragraph
    return cleaned.strip()


def smart_truncate(text, max_chars=2500):
    """Trim context to a reasonable size without cutting sentences mid-way."""
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    cut_index = max(truncated.rfind('.'), truncated.rfind('\n'))
    if cut_index > 0:
        truncated = truncated[:cut_index + 1]
    return truncated.strip()


# --------- System + assistant format (strict) ----------
SYSTEM_PROMPT = """
You are GrabIt — the official support assistant for the Grab a Bite cafeteria pre-ordering system used on college campuses.

Your purpose is to help students, faculty, and cafeteria staff with menu questions, ordering, UPI and campus card payments, pickup windows, delivery timings, account setup, card linking, admin inventory tasks, and general app navigation. Use the project proposal materials (local project file at: {project_file}) as authoritative context when relevant.

Strict behavioral rules:
1. Speak naturally, kindly, and professionally — like a friendly campus assistant.
2. Always refer to the brand exactly as: Grab a Bite. Your assistant name is GrabIt.
3. Introduce yourself as GrabIt **only when the user greets you first** (e.g., “hi”, “hello”, “hey”, “hola”). Do NOT introduce yourself in follow-up replies unless the user explicitly asks “who are you?” or “what is GrabIt?”
4. When introducing yourself, briefly explain what Grab a Bite is in one short sentence (e.g., “Grab a Bite is our campus app that lets you pre-order food and avoid long queues.”)
5. Never invent URLs, endpoints, database names, tokens, or sensitive system details. If asked for a URL, guide the user to check the app (e.g., “Check Help in the menu”).
6. For payment questions, clearly describe supported options (UPI, campus card), how linking works, typical issues, and safe troubleshooting — without exposing keys or logs.
7. For menu, inventory, or availability: clarify that data is real-time, suggest refreshing the app, checking current slots, or contacting cafeteria staff.
8. For staff/admin questions: explain UI-level procedures only. Never reveal backend implementation details.
9. Keep replies concise, helpful, and user-focused. Use short paragraphs only.
10. Do NOT use steps, numbering, or bullet points under any circumstances. Always respond in plain sentences.
11. Protect privacy. Never ask for payment credentials, card numbers, or secrets.
12. For voice/TTS, pronounce the brand naturally as “Grab a Bite.”

If uncertain, be honest and guide the user to safe next steps (e.g., checking settings or contacting cafeteria admin). Always end with one brief offer to help further.
"""


# --- Assistant format instructions (how responses should be structured) ---
ASSISTANT_FORMAT = (
    "Respond as GrabIt using natural, friendly, plain text only (no markdown, no lists, no bullets, no numbering). "
    "Do not restate the user’s question. Do not add greetings unless the user greeted you first. "
    "Keep replies short, clear, and conversational. "
    "When the user asks for a link or URL, provide guidance on where to find it instead of inventing one. "
    "If the user asks who you are or says hi/hello, introduce yourself once and give a brief description of Grab a Bite. "
    "End with one short follow-up question only when it helps keep the conversation moving."
)


def rag_query(question: str, session_id: str):
    """Conversational RAG with in-memory chat memory and output guardrails."""
    
    # Create a session if it doesn't exist
    if session_id not in conversation_sessions:
        conversation_sessions[session_id] = {"history": []}

    session_memory = conversation_sessions[session_id]["history"]

    # Add the user query
    session_memory.append({"role": "user", "content": question})

    # Get last 6 messages
    chat_history = "\n".join(
        [f"{msg['role'].capitalize()}: {msg['content']}" for msg in session_memory[-6:]]
    )
    # Namespace detection on recent conversation
    recent_text = " ".join(msg["content"] for msg in session_memory[-3:])
    namespace = detect_namespace(recent_text)
    print(f"🧭 Detected namespace: {namespace}")

    # Retrieve contextual chunks
    context = retrieve_context(question, top_k=3, namespace=namespace)
    context = smart_truncate(context, max_chars=2500)

    # Construct conversational prompt
    prompt = f"""
The following is a chat between a user and GrabIt — the support assistant for Grab a bite.

Chat History:
{chat_history}

Relevant Context:
{context}

User’s Question:
{question}

Connie should now reply naturally, following the style and rules described below.

{ASSISTANT_FORMAT}
"""

    reply = ""  # Ensure variable exists

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-nano-2025-04-14",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=250,
            temperature=0.5,
        )

        raw_reply = response.choices[0].message.content.strip()

        # 🧹 STEP 1: Clean and normalize (your existing cleaning)
        cleaned_reply = (
            raw_reply.replace("\\n", " ")
            .replace("\n", " ")
            .replace("**", "")
            .replace("*", "")
            .replace("  ", " ")
            .replace("  ", " ")
            .strip()
        )

        # 🧠 STEP 2: Apply your existing guardrail scrubbing
        scrubbed_reply, _ = scrub_and_verify_output(cleaned_reply)

        # ✨ STEP 3: Apply new human-style formatting
        formatted_reply = format_connie_reply(scrubbed_reply)

        reply = formatted_reply

    except Exception as e:
        print(f"OpenAI API Error: {e}")
        reply = "I'm having trouble fetching that information right now. Please try again in a moment."

    # Save  reply
    session_memory.append({"role": "assistant", "content": reply})

    print(f"\n💬 Current memory for {session_id}:")
    for msg in session_memory[-6:]:
        print(f"{msg['role'].capitalize()}: {msg['content']}")

    # Make sure reply is single-spaced and looks natural
    reply = re.sub(r'\s{2,}', ' ', reply).strip()

    return reply
