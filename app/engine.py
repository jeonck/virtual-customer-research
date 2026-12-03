"""Demo interview engine — transparent, rule-based, fully deterministic.

The core method of this app (from the Threads post that inspired it):
ask virtual customers "왜 구매하지 않을 건가요?" — objections reveal
product flaws better than positive answers.

In demo mode there is NO LLM. Each persona's objection is computed from
its own attributes with the scoring rules below, and every rule is
documented here so anyone can read exactly why a persona objected.
The same aggregation code is reused for live-mode (LLM) answers, so a
demo run and a live run produce the same output shape.

Objection categories (fixed order — also the tie-break order):
    price, taste_trust, habit_health, subscription, alternative,
    delivery_storage, digital

Honesty: every demo answer carries generated_by="template" and the
README/UI label demo outputs as template-generated from persona
attributes, NOT real LLM answers and NOT real consumer opinions.
"""

from __future__ import annotations

from collections import Counter, defaultdict

from .config import Product
from .personas import Persona

CATEGORIES = [
    ("price", "가격이 부담돼요"),
    ("taste_trust", "맛이 믿기지 않아요"),
    ("habit_health", "우리 집 식습관·건강이랑 안 맞아요"),
    ("subscription", "구독이 부담스러워요"),
    ("alternative", "이미 대안이 있어요"),
    ("delivery_storage", "배송·보관이 불편해요"),
    ("digital", "주문·이용이 어려울 것 같아요"),
]
CATEGORY_ORDER = [c for c, _ in CATEGORIES]
CATEGORY_LABEL = dict(CATEGORIES)

# --- Keyword signals (searched verbatim in the persona's own text) ---
HEALTH_KW = ["혈당", "혈압", "저염", "당뇨", "비만", "공복혈당", "건강"]
COOK_KW = ["조리", "손맛", "장아찌", "된장", "고추장", "집밥", "밑반찬", "나물"]
EATOUT_KW = ["맛집", "외식", "미식"]
SAVE_KW = ["저축", "가계", "생활비", "등록금", "절약"]
STABILITY_KW = ["무리한", "안정", "소박", "평온"]


def _has(text: str, keywords) -> bool:
    return any(k in text for k in keywords)


def _no_job(persona: Persona) -> bool:
    return "무직" in persona.occupation or "구직중" in persona.occupation


def score_objections(persona: Persona, product: Product) -> dict[str, int]:
    """Score every objection category for one persona.

    Rules (each line is one documented signal; scores are additive):
    - price: base 1; +2 no regular income; +1 age 60+; +1 raising kids;
      +1 saving/budget language in goals.
    - taste_trust: base 1; +2 cooking skill/pride; +1 eats out / foodie;
      +1 age 60+ (settled taste).
    - habit_health: +2 health keywords (blood sugar, blood pressure,
      low-salt, diabetes, obesity); +1 cooks at home; +1 lives with parents.
    - subscription: base 1; +2 age 70+; +1 age 60+; +1 stability language.
    - alternative: +2 lives with parents (home cooking exists);
      +1 foodie/out-eating habits; +1 cooking skill.
    - delivery_storage: +2 lives alone (fixed 2-serving box does not fit);
      +1 raising kids (2 servings short for the household).
    - digital: +2 age 75+; +1 age 65+; +1 low formal education;
      +1 still adapting to smartphones (says so in goals).
    """
    blob = persona.text_blob
    goals = persona.goals
    skills_hobbies = " ".join(persona.skills + persona.hobbies)
    scores = {c: 0 for c in CATEGORY_ORDER}

    # price
    scores["price"] = 1
    if _no_job(persona):
        scores["price"] += 2
    if persona.age >= 60:
        scores["price"] += 1
    if "자녀" in persona.family_type:
        scores["price"] += 1
    if _has(goals, SAVE_KW):
        scores["price"] += 1

    # taste_trust
    scores["taste_trust"] = 1
    if _has(skills_hobbies + persona.persona, COOK_KW):
        scores["taste_trust"] += 2
    if _has(" ".join(persona.hobbies), EATOUT_KW):
        scores["taste_trust"] += 1
    if persona.age >= 60:
        scores["taste_trust"] += 1

    # habit_health
    if _has(blob, HEALTH_KW):
        scores["habit_health"] += 2
    if "집밥" in persona.persona or "직접" in " ".join(persona.hobbies):
        scores["habit_health"] += 1
    if persona.family_type == "부모와 동거":
        scores["habit_health"] += 1

    # subscription
    scores["subscription"] = 1
    if persona.age >= 70:
        scores["subscription"] += 2
    elif persona.age >= 60:
        scores["subscription"] += 1
    if _has(goals, STABILITY_KW):
        scores["subscription"] += 1

    # alternative
    if persona.family_type == "부모와 동거":
        scores["alternative"] += 2
    if _has(" ".join(persona.hobbies), EATOUT_KW):
        scores["alternative"] += 1
    if _has(" ".join(persona.skills), COOK_KW):
        scores["alternative"] += 1

    # delivery_storage
    if persona.family_type.startswith("혼자 거주"):
        scores["delivery_storage"] += 2
    if "자녀" in persona.family_type:
        scores["delivery_storage"] += 1

    # digital
    if persona.age >= 75:
        scores["digital"] += 2
    elif persona.age >= 65:
        scores["digital"] += 1
    if persona.education_level in ("무학", "초등학교"):
        scores["digital"] += 1
    if "스마트폰" in goals:
        scores["digital"] += 1

    return scores


def _rank(scores: dict[str, int]) -> list[str]:
    """Categories by score desc, ties broken by the fixed category order."""
    return sorted(CATEGORY_ORDER, key=lambda c: (-scores[c], CATEGORY_ORDER.index(c)))


def _reason(persona: Persona, category: str, product: Product) -> str:
    """One grounded reason line: template + the persona's real attributes."""
    price = f"{product.price_krw:,}"
    age, occ = persona.age, persona.occupation
    if category == "price":
        if _no_job(persona):
            return (
                f"{age}세 {occ}으로 정기 소득이 없는 상황에서 월 {price}원 "
                "고정 지출은 선뜻 결정하기 어렵습니다."
            )
        if "자녀" in persona.family_type:
            return (
                f"{age}세, 아이들 키우는 집이라 매달 {price}원이 고정으로 "
                "나가는 게 부담스럽습니다. 써보고 결정할 수도 없어서 더 "
                "망설여집니다."
            )
        if persona.age >= 60:
            return (
                f"{age}세, 고정 지출을 늘리기 조심스러운 나이에 월 {price}원 "
                "정기결제는 부담입니다."
            )
        return (
            f"{age}세 {occ}의 입장에서, 월 {price}원 — 맛도 안 본 상태에서 "
            "매달 나가는 돈이라 첫 결제가 망설여집니다."
        )
    if category == "taste_trust":
        return (
            f"{age}세 {occ}, 사진만 보고 맛을 믿기 어렵습니다. "
            "첫 주문 전에 맛을 확인할 방법이 없습니다."
        )
    if category == "habit_health":
        return (
            f"{age}세, 건강을 챙기는 입장에서 메뉴의 당·나트륨 정보가 "
            "보이지 않으면 선뜻 주문하기 어렵습니다. 우리 집 식습관과 "
            "맞을지 확신이 안 섭니다."
        )
    if category == "subscription":
        return (
            f"{age}세, 매주 자동으로 결제되는 구독은 부담스럽습니다. "
            "건너뛰기나 해지가 쉬운지부터 확인하고 싶어집니다."
        )
    if category == "alternative":
        if persona.family_type == "부모와 동거":
            return (
                f"{age}세, 집에서 부모님이 해주시는 밥이 있는데, 굳이 "
                "밀키트를 시킬 이유가 잘 안 보입니다."
            )
        return (
            f"{age}세 {occ}, 동네 맛집이나 배달앱도 많은데, "
            f"{product.name}이어야 하는 이유가 페이지에서 안 보입니다."
        )
    if category == "delivery_storage":
        if persona.family_type.startswith("혼자 거주"):
            return (
                f"{age}세, 혼자 사는데 {product.servings}씩 오면 냉장고에 "
                "쌓이기만 합니다. 1인분 옵션이 없어서 안 맞습니다."
            )
        return (
            f"{age}세 {persona.family_type} 가구 — 식구가 많은 집엔 "
            f"{product.servings}이 모자라고, 양 조절도 안 돼서 "
            "우리 집 구성엔 안 맞습니다."
        )
    # digital
    return (
        f"{age}세, 앱 설치하고 회원가입하고 결제까지 — 주문 과정이 "
        "복잡해 보이면 중간에 포기하게 됩니다."
    )


def interview_persona_demo(persona: Persona, product: Product) -> dict:
    """One demo interview: template-generated, labelled as such."""
    scores = score_objections(persona, product)
    ranked = _rank(scores)
    primary, secondary = ranked[0], ranked[1]
    return {
        "persona_uuid": persona.uuid,
        "persona_label": persona.label,
        "age_band": persona.band,
        "region": persona.region,
        "province": persona.province,
        "primary": {
            "category": primary,
            "label": CATEGORY_LABEL[primary],
            "score": scores[primary],
            "reason": _reason(persona, primary, product),
        },
        "secondary": {
            "category": secondary,
            "label": CATEGORY_LABEL[secondary],
            "score": scores[secondary],
            "reason": _reason(persona, secondary, product),
        }
        if scores[secondary] > 0
        else None,
        "generated_by": "template",
    }


def aggregate(interviews: list[dict], product: Product) -> dict:
    """Rank objections, break down by segment, derive drop-off + reviews.

    Invariants checked by scripts/eval.py: ranking counts sum to N,
    and every segment breakdown sums to its segment total.
    """
    n = len(interviews)
    counts = Counter(i["primary"]["category"] for i in interviews)
    ranking = [
        {
            "category": c,
            "label": CATEGORY_LABEL[c],
            "count": counts.get(c, 0),
            "share": round(counts.get(c, 0) / n, 3) if n else 0.0,
        }
        for c in CATEGORY_ORDER
        if counts.get(c, 0) > 0
    ]
    ranking.sort(key=lambda r: (-r["count"], CATEGORY_ORDER.index(r["category"])))

    def _segment(key_fn) -> list[dict]:
        groups: dict[str, list[dict]] = defaultdict(list)
        for iv in interviews:
            groups[key_fn(iv)].append(iv)
        out = []
        for name in sorted(groups):
            g = groups[name]
            c = Counter(x["primary"]["category"] for x in g)
            top = max(c, key=lambda k: (c[k], -CATEGORY_ORDER.index(k)))
            out.append(
                {
                    "segment": name,
                    "n": len(g),
                    "top_objection": top,
                    "top_objection_label": CATEGORY_LABEL[top],
                    "top_objection_count": c[top],
                    "counts": {k: c[k] for k in CATEGORY_ORDER if c.get(k)},
                }
            )
        return out

    by_age = _segment(lambda iv: iv["age_band"])
    by_region = _segment(lambda iv: iv["region"])
    return {
        "n": n,
        "objection_ranking": ranking,
        "segments": {"by_age_band": by_age, "by_region": by_region},
        "dropoff_factors": _dropoff_factors(ranking, n, product),
        "negative_reviews": _negative_reviews(ranking, interviews, product),
    }


DROPOFF_MAP = {
    "price": (
        "가격·배송비 첫 화면",
        "월 {price}원이라는 숫자가 첫 화면에 크게 보이고, 배송비가 별도인지, "
        "첫 달 할인이 있는지 바로 안 보이면 이탈합니다.",
        "상세페이지 최상단 가격 영역",
    ),
    "taste_trust": (
        "맛 보장·후기 부재",
        "처음 보는 브랜드의 맛을 믿을 근거(실제 후기, 맛 보장, 샘플)가 없으면 "
        "장바구니에서 멈춥니다.",
        "상세페이지 후기·맛 보장 영역",
    ),
    "habit_health": (
        "메뉴·영양 정보 부족",
        "건강을 챙기는 고객은 메뉴의 당·나트륨 정보를 확인하고 싶어합니다. "
        "없으면 이탈합니다.",
        "메뉴 상세·영양 정보 영역",
    ),
    "subscription": (
        "정기배송 약정 문구",
        "'매주 자동결제'라는 문구와 해지·건너뛰기 방법이 한눈에 안 들어오면 "
        "가입을 미룹니다.",
        "구매 버튼 주변 약정 안내",
    ),
    "alternative": (
        "차별점 부족",
        "동네 맛집·배달앱과 비교했을 때 이 제품이어야 하는 이유가 페이지에 "
        "없으면 이탈합니다.",
        "상세페이지 상단 차별점 영역",
    ),
    "delivery_storage": (
        "구성·배송 조건 불일치",
        "{servings} 고정 구성이 1인 가구나 대가족 모두에게 안 맞아 "
        "'우리 집엔 안 맞네' 하고 나갑니다.",
        "구성 선택·배송 안내 영역",
    ),
    "digital": (
        "주문 절차 복잡",
        "앱 설치·회원가입이 필수면, 특히 60대 이상 고객이 중간에 포기합니다.",
        "주문·결제 단계",
    ),
}


def _dropoff_factors(ranking: list[dict], n: int, product: Product) -> list[dict]:
    out = []
    for r in ranking[:4]:
        title, detail, spot = DROPOFF_MAP[r["category"]]
        detail = detail.format(
            price=f"{product.price_krw:,}", servings=product.servings
        )
        out.append(
            {
                "objection_category": r["category"],
                "objection_label": r["label"],
                "share": r["share"],
                "title": title,
                "detail": detail,
                "page_spot": spot,
            }
        )
    return out


REVIEW_TEMPLATES = {
    "price": (
        1,
        "월 6만 원이면 차라리 동네 맛집 가지",
        "59,000원에 배송비까지 붙으면 한 끼에 만 원이 훌쩍 넘어요. 맛도 안 본 "
        "상태에서 매달 나가는 돈이라 첫 달 만에 해지했어요.",
    ),
    "taste_trust": (
        2,
        "기대했던 집밥 맛이 아니에요",
        "레시피대로 했는데 간이 제 입맛엔 안 맞았어요. 사진이랑 실물이 달라서 "
        "두 번 다시는 안 시킬 것 같아요.",
    ),
    "habit_health": (
        2,
        "건강 챙기는 사람한텐 안 맞아요",
        "메뉴마다 당이랑 나트륨 정보가 없어서 혈당 관리하는 저한텐 불안해요. "
        "먹고 나서야 알겠더라고요.",
    ),
    "subscription": (
        2,
        "해지하려고 했더니 절차가 너무 복잡해요",
        "건너뛰기 버튼을 못 찾아서 결국 한 달을 더 냈어요. 정기결제라더니 "
        "해지는 왜 이렇게 어렵나요.",
    ),
    "alternative": (
        2,
        "굳이 이걸 시킬 이유가 없어요",
        "동네 반찬가게나 배달앱이 더 싸고 편해요. 뭐가 다른지 모르겠어요.",
    ),
    "delivery_storage": (
        2,
        "2인분이라 혼자 사는 저한텐 안 맞아요",
        "혼자 사는데 2인분씩 오니 냉장고에 쌓이기만 해요. 1인분 옵션이 "
        "있었으면 좋겠어요.",
    ),
    "digital": (
        2,
        "주문이 너무 어려워요",
        "앱 깔고 회원가입하고… 하다가 중간에 포기했어요. 전화 주문이라도 "
        "되면 좋겠어요.",
    ),
}


def _negative_reviews(
    ranking: list[dict], interviews: list[dict], product: Product
) -> list[dict]:
    """3–5 predicted negative reviews, grounded in the top objections.

    Persona labels are anonymous (age band + region + occupation group);
    no names or uuids are shown.
    """
    top = [r["category"] for r in ranking[:4]]
    if not top:
        return []
    reviews = []
    used_uuids: set[str] = set()
    for i, category in enumerate(top):
        stars, title, body = REVIEW_TEMPLATES[category]
        if i == 0:
            stars = 1
        # Ground the label in a real interviewed persona of that category,
        # a different one per review (no duplicate labels).
        match = next(
            (
                iv
                for iv in interviews
                if iv["primary"]["category"] == category
                and iv["persona_uuid"] not in used_uuids
            ),
            interviews[0],
        )
        used_uuids.add(match["persona_uuid"])
        reviews.append(
            {
                "stars": stars,
                "title": title,
                "body": body,
                "objection_category": category,
                "objection_label": CATEGORY_LABEL[category],
                "persona_label": match["persona_label"],
                "generated_by": "template",
            }
        )
    return reviews


def ab_test(
    personas: list[Persona], interviews: list[dict], product: Product
) -> dict:
    """Ad-copy A/B simulation (demo: deterministic affinity scoring).

    Variant A (편의형) appeals to busy 25–49-year-olds with kids.
    Variant B (정통형) appeals to cooking pride and 60+ customers.
    High price sensitivity dampens both. Scores are 0–10, per segment
    means — a simulation for direction, NOT a measurement.
    """
    by_uuid = {iv["persona_uuid"]: iv for iv in interviews}
    rows = []
    for p in personas:
        iv = by_uuid.get(p.uuid)
        if iv is None:
            continue
        convenience = 0
        if 25 <= p.age <= 49:
            convenience += 1
            if "자녀" in p.family_type and "무직" not in p.occupation:
                convenience += 2
        authenticity = 0
        if _has(" ".join(p.skills + p.hobbies), COOK_KW):
            authenticity += 2
        if p.age >= 60:
            authenticity += 1
        damp = 1 if iv["primary"]["score"] >= 4 and iv["primary"]["category"] == "price" else 0
        score_a = max(0, min(10, 5 + convenience - damp))
        score_b = max(0, min(10, 5 + authenticity - damp))
        rows.append(
            {
                "persona_uuid": p.uuid,
                "age_band": p.band,
                "region": p.region,
                "score_a": score_a,
                "score_b": score_b,
            }
        )

    def _summarise(group_rows: list[dict]) -> dict:
        n = len(group_rows)
        mean_a = round(sum(r["score_a"] for r in group_rows) / n, 2) if n else 0.0
        mean_b = round(sum(r["score_b"] for r in group_rows) / n, 2) if n else 0.0
        return {
            "n": n,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "winner": "A" if mean_a > mean_b else ("B" if mean_b > mean_a else "tie"),
        }

    by_age: dict[str, list[dict]] = defaultdict(list)
    by_region: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_age[r["age_band"]].append(r)
        by_region[r["region"]].append(r)
    overall = _summarise(rows)
    return {
        "variant_a": {"title": product.ad_copy_a_title, "copy": product.ad_copy_a},
        "variant_b": {"title": product.ad_copy_b_title, "copy": product.ad_copy_b},
        "overall": overall,
        "by_age_band": [
            {"segment": k, **_summarise(v)} for k, v in sorted(by_age.items())
        ],
        "by_region": [
            {"segment": k, **_summarise(v)} for k, v in sorted(by_region.items())
        ],
        "note": (
            "시뮬레이션입니다. 페르소나 속성에서 도출한 친화도 점수이지, "
            "실제 광고 노출·클릭 측정값이 아닙니다."
        ),
    }
