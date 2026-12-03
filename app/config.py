"""Configuration for the virtual-customer-research app.

Two modes, both configured by environment variables:

- ``demo`` (default): interviews a bundled sample of 25 REAL rows from
  nvidia/Nemotron-Personas-Korea (see data/sample_personas.json) with a
  transparent rule/template engine. No keys, no downloads, no network.
  Outputs are labelled template-generated, never LLM answers.
- ``live``: streams a fresh sample from the Hugging Face dataset
  (rows API, never a full download) and interviews each persona with
  Claude Haiku via the Anthropic API (ANTHROPIC_API_KEY required).

The demo product is fictional and labelled as such everywhere.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


@dataclass
class Product:
    """A product to test. The default is the fictional demo product."""

    name: str = "밥상연구소 밀키트 정기배송"
    description: str = (
        "주 3회, 2인분 밀키트 정기배송. 손질된 재료와 레시피 카드가 함께 오고, "
        "조리 시간 15분. 한식 위주 메뉴, 매주 메뉴 변경."
    )
    price_krw: int = 59000
    price_label: str = "월 59,000원"
    servings: str = "2인분"
    frequency: str = "주 3회"
    target: str = "바쁜 30–40대 맞벌이 가구, 2인 이상 가구"
    fictional: bool = True
    ad_copy_a_title: str = "편의형 카피"
    ad_copy_a: str = "퇴근 후 15분, 따뜻한 집밥 — 손질부터 레시피까지 다 준비했어요"
    ad_copy_b_title: str = "정통형 카피"
    ad_copy_b: str = "엄마 손맛 그대로 — 재료 본연의 맛을 살린 정직한 한식"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "price_krw": self.price_krw,
            "price_label": self.price_label,
            "servings": self.servings,
            "frequency": self.frequency,
            "target": self.target,
            "fictional": self.fictional,
            "ad_copy_a_title": self.ad_copy_a_title,
            "ad_copy_a": self.ad_copy_a,
            "ad_copy_b_title": self.ad_copy_b_title,
            "ad_copy_b": self.ad_copy_b,
        }


DEMO_PRODUCT = Product()


@dataclass
class Settings:
    """All settings, read from the environment at construction time."""

    mode: str = "demo"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-5-5"
    hf_dataset: str = "nvidia/Nemotron-Personas-Korea"
    hf_dataset_rows_total: int = 1000000
    sample_n: int = 20
    sample_seed: int = 7
    data_file: str = "data/sample_personas.json"
    host: str = "0.0.0.0"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        mode = _env("VCR_MODE", "").strip().lower()
        if not mode:
            mode = "live" if _env("ANTHROPIC_API_KEY") else "demo"
        if mode not in ("demo", "live"):
            raise ValueError(f"Unknown VCR_MODE: {mode!r} (demo | live)")
        return cls(
            mode=mode,
            anthropic_api_key=_env("ANTHROPIC_API_KEY", ""),
            anthropic_model=_env("ANTHROPIC_MODEL", "claude-haiku-5-5"),
            hf_dataset=_env("HF_DATASET", "nvidia/Nemotron-Personas-Korea"),
            hf_dataset_rows_total=_env_int("HF_DATASET_ROWS_TOTAL", 1000000),
            sample_n=_env_int("VCR_SAMPLE_N", 20),
            sample_seed=_env_int("VCR_SAMPLE_SEED", 7),
            data_file=_env("VCR_DATA_FILE", "data/sample_personas.json"),
            host=_env("VCR_HOST", "0.0.0.0"),
            port=_env_int("VCR_PORT", 8000),
        )

    @property
    def llm_configured(self) -> bool:
        return bool(self.anthropic_api_key)

    def describe(self) -> dict:
        """Safe summary for logs/health endpoints (no secrets)."""
        return {
            "mode": self.mode,
            "anthropic_model": self.anthropic_model,
            "llm_configured": self.llm_configured,
            "hf_dataset": self.hf_dataset,
            "sample_n": self.sample_n,
            "sample_seed": self.sample_seed,
        }
