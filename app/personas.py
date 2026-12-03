"""Persona loading and sampling.

A Persona is one row of nvidia/Nemotron-Personas-Korea, trimmed to the
fields the interview engine uses (see data/sample_personas.json provenance
for exactly which fields were kept and dropped). Every persona keeps its
original ``uuid`` and ``row_idx`` so any row can be re-fetched from the
source dataset and verified (GET /rows?offset=<row_idx>&length=1).

Two sources:
- bundled sample (demo mode): data/sample_personas.json, 25 real rows.
- live sample (live mode): fresh rows streamed from the Hugging Face
  datasets-server rows API at random offsets. The 1M-row dataset is
  NEVER downloaded wholesale.
"""

from __future__ import annotations

import ast
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import httpx

CAPITAL_AREA = {"서울", "경기", "인천"}

REQUIRED_FIELDS = [
    "uuid",
    "row_idx",
    "sex",
    "age",
    "marital_status",
    "family_type",
    "housing_type",
    "education_level",
    "bachelors_field",
    "occupation",
    "district",
    "province",
    "country",
    "persona",
    "cultural_background",
    "skills_and_expertise_list",
    "hobbies_and_interests_list",
    "career_goals_and_ambitions",
]


def age_band(age: int) -> str:
    """Age band label used for segment breakdowns."""
    if age < 30:
        return "19–29"
    if age < 40:
        return "30–39"
    if age < 50:
        return "40–49"
    if age < 60:
        return "50–59"
    if age < 70:
        return "60–69"
    return "70+"


@dataclass
class Persona:
    uuid: str
    row_idx: int
    sex: str
    age: int
    marital_status: str
    family_type: str
    housing_type: str
    education_level: str
    bachelors_field: str
    occupation: str
    district: str
    province: str
    country: str
    persona: str
    cultural_background: str
    skills: list = field(default_factory=list)
    hobbies: list = field(default_factory=list)
    goals: str = ""

    @property
    def band(self) -> str:
        return age_band(self.age)

    @property
    def region(self) -> str:
        """수도권 vs 비수도권 — the only region split the app uses."""
        return "수도권" if self.province in CAPITAL_AREA else "비수도권"

    @property
    def label(self) -> str:
        """Anonymous display label. Never includes a name or uuid."""
        return f"{self.band} · {self.sex} · {self.province} · {self.occupation}"

    @property
    def text_blob(self) -> str:
        """All free text, for keyword signals. One string, searched verbatim."""
        return " ".join(
            [self.persona, self.cultural_background, self.goals]
            + self.skills
            + self.hobbies
        )

    def to_dict(self) -> dict:
        return {
            "uuid": self.uuid,
            "row_idx": self.row_idx,
            "sex": self.sex,
            "age": self.age,
            "age_band": self.band,
            "region": self.region,
            "marital_status": self.marital_status,
            "family_type": self.family_type,
            "housing_type": self.housing_type,
            "education_level": self.education_level,
            "bachelors_field": self.bachelors_field,
            "occupation": self.occupation,
            "district": self.district,
            "province": self.province,
            "country": self.country,
            "persona": self.persona,
            "cultural_background": self.cultural_background,
            "skills_and_expertise_list": self.skills,
            "hobbies_and_interests_list": self.hobbies,
            "career_goals_and_ambitions": self.goals,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Persona":
        missing = [f for f in REQUIRED_FIELDS if f not in d]
        if missing:
            raise ValueError(f"Persona {d.get('uuid', '?')!r} missing fields: {missing}")
        return cls(
            uuid=str(d["uuid"]),
            row_idx=int(d["row_idx"]),
            sex=str(d["sex"]),
            age=int(d["age"]),
            marital_status=str(d["marital_status"]),
            family_type=str(d["family_type"]),
            housing_type=str(d["housing_type"]),
            education_level=str(d["education_level"]),
            bachelors_field=str(d["bachelors_field"]),
            occupation=str(d["occupation"]),
            district=str(d["district"]),
            province=str(d["province"]),
            country=str(d["country"]),
            persona=str(d["persona"]),
            cultural_background=str(d["cultural_background"]),
            skills=list(d["skills_and_expertise_list"]),
            hobbies=list(d["hobbies_and_interests_list"]),
            goals=str(d["career_goals_and_ambitions"]),
        )


def _parse_list_field(value) -> list:
    """The dataset stores lists as a string like \"['a', 'b']\"."""
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except (ValueError, SyntaxError):
            pass
        return [value] if value else []
    return []


def persona_from_hf_row(row: dict, row_idx: int) -> Persona:
    """Build a Persona from one full 26-field dataset row (live mode)."""
    return Persona(
        uuid=str(row["uuid"]),
        row_idx=int(row_idx),
        sex=str(row["sex"]),
        age=int(row["age"]),
        marital_status=str(row["marital_status"]),
        family_type=str(row["family_type"]),
        housing_type=str(row["housing_type"]),
        education_level=str(row["education_level"]),
        bachelors_field=str(row["bachelors_field"]),
        occupation=str(row["occupation"]),
        district=str(row["district"]),
        province=str(row["province"]),
        country=str(row["country"]),
        persona=str(row["persona"]),
        cultural_background=str(row["cultural_background"]),
        skills=_parse_list_field(row.get("skills_and_expertise_list", [])),
        hobbies=_parse_list_field(row.get("hobbies_and_interests_list", [])),
        goals=str(row["career_goals_and_ambitions"]),
    )


def load_bundled_sample(data_file: str | Path) -> list[Persona]:
    """Load the bundled real-row sample (demo mode)."""
    with open(data_file, encoding="utf-8") as f:
        data = json.load(f)
    return [Persona.from_dict(r) for r in data["personas"]]


def load_provenance(data_file: str | Path) -> dict:
    with open(data_file, encoding="utf-8") as f:
        return json.load(f)["provenance"]


def sample_personas(personas: list[Persona], n: int, seed: int) -> list[Persona]:
    """Deterministic sample: same seed always picks the same personas."""
    if n >= len(personas):
        return list(personas)
    rng = random.Random(seed)
    return rng.sample(personas, n)


def http_client(timeout: float = 30.0) -> httpx.Client:
    """An httpx client that survives hostile proxy env vars.

    httpx builds URL patterns from every NO_PROXY entry, and bracketed
    IPv6 entries such as ``[::1]`` (common in container/VM defaults)
    crash its URL parser with ``InvalidURL: Invalid port: ':1]'``.
    Building the client with ``trust_env=False`` plus the proxy taken
    explicitly from the environment avoids parsing NO_PROXY at all.
    """
    proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or None
    )
    return httpx.Client(timeout=timeout, trust_env=False, proxy=proxy)


def fetch_live_sample(
    dataset: str,
    n: int,
    seed: int,
    rows_total: int = 1000000,
    timeout: float = 30.0,
) -> list[Persona]:
    """Stream a fresh sample from the HF datasets-server rows API.

    Fetches 6-row pages at random offsets until ``n`` unique rows are
    collected. Only the requested rows cross the network — the dataset
    (4.2 GB) is never downloaded.
    """
    rng = random.Random(seed)
    seen: set[str] = set()
    out: list[Persona] = []
    base = "https://datasets-server.huggingface.co/rows"
    tries = 0
    with http_client(timeout) as client:
        while len(out) < n and tries < 20:
            tries += 1
            offset = rng.randrange(0, max(1, rows_total - 6))
            url = (
                f"{base}?dataset={dataset.replace('/', '%2F')}"
                f"&config=default&split=train&offset={offset}&length=6"
            )
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("rows", []):
                row = item["row"]
                if row["uuid"] in seen:
                    continue
                seen.add(row["uuid"])
                out.append(persona_from_hf_row(row, item["row_idx"]))
                if len(out) >= n:
                    break
    if len(out) < n:
        raise RuntimeError(
            f"Live sampling returned only {len(out)} of {n} requested rows."
        )
    return out
