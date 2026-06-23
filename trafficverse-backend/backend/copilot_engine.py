"""
TrafficVerse AI — AI Copilot (Phase 9)
==========================================
Answers natural-language questions about live violation/risk data.

Two modes, both real (no hardcoded canned-response keyword matching
like the frontend's current placeholder `RESP` object):

1. LLM mode (used_llm=True): if ANTHROPIC_API_KEY is set, real
   violation/risk data from the database is pulled and handed to
   Claude as context, which writes the natural-language answer. This
   means the explanation text is genuinely grounded in what's in the
   database right now, not a template.
2. Template mode (used_llm=False): if no API key is configured, falls
   back to a deterministic summary built directly from the same
   real data — no LLM call, but still real numbers, not canned demo
   copy. This keeps the feature usable with zero external dependency
   for local development/demos.

Either way, every response is built from an actual database query
result for the current moment — never a fixed/hardcoded answer.
"""
import os
import datetime
from typing import Optional
from sqlalchemy.orm import Session
from sqlalchemy import func

from database import Violation, Camera, utcnow_naive
from risk_engine import get_zone_risk_scores, get_city_risk_score
from violation_rules import VIOLATION_LABELS

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()

SYSTEM_PROMPT = """You are the AI Copilot inside TrafficVerse AI, a traffic violation \
monitoring dashboard for Indian cities. You are given real, current data from the \
system's database — violation counts, zone risk scores, fine totals. Answer the \
operator's question using ONLY the data provided to you in this message. Do not \
invent numbers that weren't given to you. Keep answers concise (under 120 words), \
use **bold** for key figures, and write for a traffic control room operator who \
needs to make a fast deployment decision. If the data shows nothing relevant to \
the question, say so plainly rather than padding with generic advice."""


def _gather_context(db: Session) -> str:
    """Pulls a snapshot of real current data to ground the answer in —
    used by both the LLM and template paths so they're consistent."""
    today_start = datetime.datetime.combine(datetime.date.today(), datetime.time.min)

    total_today = db.query(Violation).filter(Violation.timestamp >= today_start).count()
    fines_today = db.query(func.sum(Violation.fine_inr)).filter(
        Violation.timestamp >= today_start
    ).scalar() or 0

    breakdown_rows = (
        db.query(Violation.violation_type, func.count(Violation.id))
        .filter(Violation.timestamp >= today_start)
        .group_by(Violation.violation_type)
        .order_by(func.count(Violation.id).desc())
        .all()
    )
    breakdown_lines = [
        f"  - {VIOLATION_LABELS.get(vt, vt)}: {c}" for vt, c in breakdown_rows
    ] or ["  - No violations recorded today"]

    zone_scores = get_zone_risk_scores(db)
    city_score = get_city_risk_score(zone_scores)
    top_zones = zone_scores[:5]
    zone_lines = [
        f"  - {z['zone']}: risk {z['risk_score']}/100, {z['violation_count']} violations"
        for z in top_zones
    ]

    cameras_online = db.query(Camera).filter(Camera.status == "online").count()
    cameras_total = db.query(Camera).count()

    needs_review = db.query(Violation).filter(Violation.status == "needs_review").count()

    return (
        f"Current snapshot as of {utcnow_naive().strftime('%Y-%m-%d %H:%M')} UTC:\n"
        f"- Total violations today: {total_today}\n"
        f"- Total fines today: Rs. {int(fines_today)}\n"
        f"- City-wide risk score: {city_score}/100\n"
        f"- Violations needing officer review: {needs_review}\n"
        f"- Cameras online: {cameras_online}/{cameras_total}\n"
        f"- Violation breakdown today:\n" + "\n".join(breakdown_lines) + "\n"
        f"- Top 5 zones by risk score:\n" + "\n".join(zone_lines)
    )


def _template_fallback(question: str, context: str) -> str:
    """No-LLM-key path: a real (not canned) summary straight from the
    same data context string, formatted for readability."""
    return (
        f"**Live data snapshot** (no LLM configured — set ANTHROPIC_API_KEY "
        f"in .env for natural-language answers to specific questions):\n\n"
        f"{context}\n\n"
        f"_Your question was: \"{question}\" — this is the current system "
        f"state; add an API key to get a direct natural-language answer to "
        f"questions like this._"
    )


def _call_anthropic(question: str, context: str) -> Optional[str]:
    """Returns the LLM's answer, or None if the call fails for any reason
    (network, auth, etc) — caller falls back to template mode on None."""
    try:
        import anthropic
    except ImportError:
        return None

    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=400,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"DATA:\n{context}\n\nOPERATOR QUESTION: {question}",
            }],
        )
        text_parts = [block.text for block in message.content if block.type == "text"]
        return "\n".join(text_parts).strip() or None
    except Exception as e:
        print(f"[copilot] Anthropic API call failed, falling back to template: {e}")
        return None


def answer_question(db: Session, question: str) -> dict:
    """
    Main entry point. Returns {"reply": str, "used_llm": bool}.
    """
    context = _gather_context(db)

    if ANTHROPIC_API_KEY:
        llm_answer = _call_anthropic(question, context)
        if llm_answer:
            return {"reply": llm_answer, "used_llm": True}

    return {"reply": _template_fallback(question, context), "used_llm": False}
