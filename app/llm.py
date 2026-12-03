"""Live interviews with Claude Haiku (Anthropic API).

Only used in live mode (VCR_MODE=live, ANTHROPIC_API_KEY set). The model
is Claude Haiku 5.5, API id ``claude-haiku-5-5`` (verified 2026-12-03
against Anthropic's migration guide; fixed id, no date suffix).

Each persona answers ONE question — "왜 구매하지 않을 건가요?" — in
its own voice, returning JSON {"objection": "<category>", "reason": "..."}.
The category must be one of the seven fixed objection categories from
app.engine; anything else is re-classified by keyword, and a total
parse failure falls back to the persona's demo template answer with
generated_by="template-fallback" so the failure is visible, not silent.

Cost note (Anthropic list pricing, short context): $0.10 / 1M input
tokens, $0.50 / 1M output tokens. One interview is roughly 600 input +
150 output tokens, so 20 interviews cost about $0.003.
"""

from __future__ import annotations

import json
import os
import re

from .config import Product, Settings
from .engine import CATEGORY_LABEL, CATEGORY_ORDER, _reason, score_objections
from .personas import Persona

SYSTEM_PROMPT = (
    "당신은 아래 페르소나의 입장에서 답하는 한국 소비자입니다. "
    "과장하지 말고, 페르소나의 나이·직업·가족·생활습관에 맞는 말투로, "
    "솔직하게 답하세요. JSON으로만 답하세요."
)


def build_anthropic_client(api_key: str):
    """Build an Anthropic client, surviving hostile proxy env vars.

    The Anthropic SDK (2.x) builds its HTTP client from the environment,
    and httpx chokes on bracketed IPv6 entries such as ``[::1]`` in
    NO_PROXY (``InvalidURL: Invalid port: ':1]'``). On a normal machine
    the default construction works; if it fails, retry with an explicit
    httpx2 client that ignores the environment and takes the proxy
    straight from HTTPS_PROXY/HTTP_PROXY.
    """
    import anthropic

    try:
        return anthropic.Anthropic(api_key=api_key)
    except Exception:  # noqa: BLE001 — fall through to the explicit client
        pass
    import httpx2

    proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or None
    )
    return anthropic.Anthropic(
        api_key=api_key,
        http_client=httpx2.Client(timeout=60.0, trust_env=False, proxy=proxy),
    )

CATEGORY_KEYWORDS = {
    "price": ["가격", "비싸", "돈", "부담", "월 "],
    "taste_trust": ["맛", "믿", "사진", "후기"],
    "habit_health": ["건강", "혈당", "혈압", "식습관", "당", "나트륨"],
    "subscription": ["구독", "정기", "자동결제", "해지"],
    "alternative": ["대안", "맛집", "배달앱", "반찬가게", "굳이"],
    "delivery_storage": ["배송", "보관", "냉장고", "2인분", "1인분"],
    "digital": ["앱", "회원가입", "주문", "어렵"],
}


def build_prompt(persona: Persona, product: Product) -> str:
    return (
        f"제품: {product.name} — {product.description}\n"
        f"가격: {product.price_label} ({product.servings}, {product.frequency})\n"
        f"타깃 고객: {product.target}\n\n"
        f"당신(페르소나): {persona.age}세 {persona.sex}, {persona.province} "
        f"{persona.district} 거주, {persona.occupation}, {persona.marital_status}, "
        f"{persona.family_type}, {persona.education_level} 졸업.\n"
        f"소개: {persona.persona}\n"
        f"배경: {persona.cultural_background}\n"
        f"취미: {', '.join(persona.hobbies)}\n"
        f"목표: {persona.goals}\n\n"
        "이 제품의 상세페이지를 보고 구매를 고민하고 있습니다. "
        "왜 구매하지 않을 건가요? 가장 큰 이유 하나를 골라 1~2문장으로 답하세요.\n"
        '반드시 다음 JSON 형식으로만 답하세요: '
        '{"objection": "<price|taste_trust|habit_health|subscription|alternative|delivery_storage|digital>", '
        '"reason": "<1~2문장>"}'
    )


def classify_by_keyword(reason: str) -> str:
    """Keyword fallback when the model returns a category we cannot use."""
    for category in CATEGORY_ORDER:
        if any(k in reason for k in CATEGORY_KEYWORDS[category]):
            return category
    return "price"


def _parse_response(text: str) -> tuple[str, str] | None:
    cleaned = re.sub(r"```(?:json)?\s*|\s*```", "", text).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    objection = str(data.get("objection", "")).strip()
    reason = str(data.get("reason", "")).strip()
    if objection not in CATEGORY_ORDER:
        objection = classify_by_keyword(reason or text)
    if not reason:
        return None
    return objection, reason


def interview_persona_live(
    client, persona: Persona, product: Product, settings: Settings
) -> dict:
    """One live interview. ``client`` is an anthropic.Anthropic instance."""
    try:
        response = client.messages.create(
            model=settings.anthropic_model,
            max_tokens=300,
            messages=[
                {"role": "user", "content": build_prompt(persona, product)},
            ],
            system=SYSTEM_PROMPT,
        )
        text = "".join(
            block.text for block in response.content if hasattr(block, "text")
        )
        parsed = _parse_response(text)
        if parsed is None:
            raise ValueError(f"Unparseable LLM response: {text[:200]!r}")
        category, reason = parsed
        return {
            "persona_uuid": persona.uuid,
            "persona_label": persona.label,
            "age_band": persona.band,
            "region": persona.region,
            "province": persona.province,
            "primary": {
                "category": category,
                "label": CATEGORY_LABEL[category],
                "score": None,
                "reason": reason,
            },
            "secondary": None,
            "generated_by": settings.anthropic_model,
        }
    except Exception as exc:  # noqa: BLE001 — fall back visibly, never silently
        scores = score_objections(persona, product)
        ranked = sorted(
            CATEGORY_ORDER, key=lambda c: (-scores[c], CATEGORY_ORDER.index(c))
        )
        top = ranked[0]
        return {
            "persona_uuid": persona.uuid,
            "persona_label": persona.label,
            "age_band": persona.band,
            "region": persona.region,
            "province": persona.province,
            "primary": {
                "category": top,
                "label": CATEGORY_LABEL[top],
                "score": scores[top],
                "reason": _reason(persona, top, product),
            },
            "secondary": None,
            "generated_by": "template-fallback",
            "fallback_error": f"{type(exc).__name__}: {exc}",
        }
