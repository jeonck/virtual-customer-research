"""Interview orchestration: one run produces all four outputs.

1. "왜 안 살 건가요?" objection interviews (ranked + by segment)
2. Ad-copy A/B simulation by segment
3. Detail-page drop-off factors
4. Predicted negative reviews

Demo mode uses the bundled real-row sample + template engine.
Live mode streams a fresh sample from Hugging Face and interviews each
persona with Claude Haiku. Both paths share the aggregation code, so
the output shape is identical.
"""

from __future__ import annotations

from .config import DEMO_PRODUCT, Product, Settings
from .engine import ab_test, aggregate, interview_persona_demo
from .llm import build_anthropic_client, interview_persona_live
from .personas import (
    fetch_live_sample,
    load_bundled_sample,
    sample_personas,
)


def run_interview(
    settings: Settings,
    product: Product | None = None,
    n: int | None = None,
    seed: int | None = None,
) -> dict:
    product = product or DEMO_PRODUCT
    n = n if n is not None else settings.sample_n
    seed = seed if seed is not None else settings.sample_seed

    if settings.mode == "live":
        if not settings.llm_configured:
            raise RuntimeError(
                "Live mode needs ANTHROPIC_API_KEY. "
                "Set it in the environment (see .env.example) or run in demo mode."
            )
        personas = fetch_live_sample(
            settings.hf_dataset, n, seed, settings.hf_dataset_rows_total
        )
        client = build_anthropic_client(settings.anthropic_api_key)
        interviews = [
            interview_persona_live(client, p, product, settings) for p in personas
        ]
        generated_by = settings.anthropic_model
        source = f"live sample from {settings.hf_dataset} (rows API, {n} rows)"
    else:
        bundled = load_bundled_sample(settings.data_file)
        personas = sample_personas(bundled, n, seed)
        interviews = [interview_persona_demo(p, product) for p in personas]
        generated_by = "template"
        source = (
            f"bundled sample: {len(bundled)} real rows from "
            f"{settings.hf_dataset} (see data/sample_personas.json)"
        )

    agg = aggregate(interviews, product)
    result = {
        "product": product.to_dict(),
        "mode": settings.mode,
        "generated_by": generated_by,
        "persona_source": source,
        "n_personas": len(personas),
        "personas_sampled": [p.uuid for p in personas],
        "interviews": interviews,
        "ab_test": ab_test(personas, interviews, product),
        "honesty_note": (
            "데모 모드 결과는 페르소나 속성에서 템플릿으로 생성한 것이며, "
            "실제 LLM 답변이나 실제 소비자 의견이 아닙니다. "
            "라이브 모드 결과는 Claude Haiku가 페르소나 입장에서 답한 것이며, "
            "그 역시 실제 소비자의 의견이 아닙니다. "
            "이 도구는 출시 전 가설을 세우는 용도이지, 구매 여부를 예측하는 "
            "측정 도구가 아닙니다."
            if settings.mode == "demo"
            else (
                "라이브 모드 결과는 Claude Haiku가 페르소나 입장에서 답한 "
                "것이며, 실제 소비자의 의견이 아닙니다. 이 도구는 출시 전 "
                "가설을 세우는 용도이지, 구매 여부를 예측하는 측정 도구가 "
                "아닙니다."
            )
        ),
        **agg,
    }
    return result
