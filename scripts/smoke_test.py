"""Smoke test: no keys, no downloads, no network.

Checks, in order:
1. The bundled sample loads: 25 real rows, all required fields, unique
   uuids, sane ages (19-99), real Korean provinces.
2. A demo interview runs end to end and produces all four outputs.
3. Aggregation invariants hold: ranking counts sum to N, segment
   breakdowns sum to their segment totals.
4. Every interview references its persona's attributes (uuid + age band
   + province match the sampled persona).
5. A/B scores are in 0..10 for every segment; reviews are 3-5, stars 1-2,
   each grounded in a top objection.
6. The FastAPI app answers /api/health, /api/personas, a full
   POST /api/interview in demo mode, and GET / 200.

Run: python scripts/smoke_test.py
Exit 0 = all checks passed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DEMO_PRODUCT, Settings  # noqa: E402
from app.engine import CATEGORY_ORDER  # noqa: E402
from app.interview import run_interview  # noqa: E402
from app.personas import REQUIRED_FIELDS, load_bundled_sample, load_provenance  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    settings = Settings(mode="demo", data_file=str(ROOT / "data" / "sample_personas.json"))

    print("1. Bundled sample")
    personas = load_bundled_sample(settings.data_file)
    check("25 rows bundled", len(personas) == 25, f"got {len(personas)}")
    uuids = [p.uuid for p in personas]
    check("uuids unique", len(set(uuids)) == len(uuids))
    check(
        "uuids look like dataset uuids (32 hex chars)",
        all(len(u) == 32 and all(c in "0123456789abcdef" for c in u) for u in uuids),
    )
    check(
        "all required fields present",
        all(all(getattr(p, f, None) not in (None, "") for f in ("uuid", "sex", "occupation", "province", "persona")) for p in personas),
    )
    check("ages in 19..99", all(19 <= p.age <= 99 for p in personas))
    check(
        "provinces are real Korean provinces",
        all(p.province in {"서울", "경기", "인천", "부산", "광주", "전북", "전라남", "충청북", "경상북", "경상남", "제주", "대구", "대전", "울산", "세종", "강원", "충청남", "전라북", "경상남도"} for p in personas),
        f"got {sorted({p.province for p in personas})}",
    )
    prov = load_provenance(settings.data_file)
    check("provenance names the dataset", prov["dataset"] == "nvidia/Nemotron-Personas-Korea")
    check("provenance states CC BY 4.0", "CC BY 4.0" in prov["license"])
    check("provenance notes the missing income field", "no_income_field" in prov)

    print("2. Demo interview (n=20)")
    result = run_interview(settings, DEMO_PRODUCT, n=20, seed=7)
    check("mode is demo", result["mode"] == "demo")
    check("generated_by is template", result["generated_by"] == "template")
    check("20 personas interviewed", result["n_personas"] == 20, f"got {result['n_personas']}")
    check("all four outputs present", all(k in result for k in ("objection_ranking", "ab_test", "dropoff_factors", "negative_reviews")))

    print("3. Aggregation invariants")
    ranking = result["objection_ranking"]
    check(
        "ranking counts sum to N",
        sum(r["count"] for r in ranking) == 20,
        f"sum={sum(r['count'] for r in ranking)}",
    )
    check("ranking categories are known", all(r["category"] in CATEGORY_ORDER for r in ranking))
    for seg in result["segments"]["by_age_band"]:
        check(
            f"age band {seg['segment']} counts sum to {seg['n']}",
            sum(seg["counts"].values()) == seg["n"],
        )
    for seg in result["segments"]["by_region"]:
        check(
            f"region {seg['segment']} counts sum to {seg['n']}",
            sum(seg["counts"].values()) == seg["n"],
        )

    print("4. Interviews reference persona attributes")
    by_uuid = {p.uuid: p for p in personas}
    sampled = [p for p in personas if p.uuid in set(result["personas_sampled"])]
    check("sampled personas are from the bundle", len(sampled) == 20)
    refs_ok = True
    for iv in result["interviews"]:
        p = by_uuid.get(iv["persona_uuid"])
        if p is None or iv["age_band"] != p.band or iv["province"] != p.province:
            refs_ok = False
        if p is not None and str(p.age) not in iv["primary"]["reason"] and p.occupation not in iv["primary"]["reason"]:
            # Reason must ground in at least one attribute: age or occupation
            # (some templates use family situation instead — accept those too)
            if p.family_type not in iv["primary"]["reason"]:
                refs_ok = False
    check("every interview grounds in persona attributes", refs_ok)
    check(
        "all demo answers labelled template",
        all(iv["generated_by"] == "template" for iv in result["interviews"]),
    )

    print("5. A/B, drop-off, reviews")
    ab = result["ab_test"]
    check("A/B overall has a winner", ab["overall"]["winner"] in ("A", "B", "tie"))
    check(
        "A/B scores in 0..10",
        all(0 <= s["mean_a"] <= 10 and 0 <= s["mean_b"] <= 10 for s in ab["by_age_band"] + ab["by_region"]),
    )
    check("drop-off factors present", 1 <= len(result["dropoff_factors"]) <= 4)
    check(
        "drop-off shares match ranking",
        all(d["share"] == next(r["share"] for r in ranking if r["category"] == d["objection_category"]) for d in result["dropoff_factors"]),
    )
    reviews = result["negative_reviews"]
    check("3-5 predicted reviews", 3 <= len(reviews) <= 5, f"got {len(reviews)}")
    check("review stars are 1-2", all(r["stars"] in (1, 2) for r in reviews))
    top_cats = {r["category"] for r in ranking[:4]}
    check(
        "every review grounds in a top objection",
        all(r["objection_category"] in top_cats for r in reviews),
    )

    print("6. FastAPI (in-process)")
    from fastapi.testclient import TestClient

    from app.api import create_app

    client = TestClient(create_app(settings))
    r = client.get("/api/health")
    check("GET /api/health 200", r.status_code == 200, str(r.status_code))
    check("health says demo", r.json().get("mode") == "demo")
    r = client.get("/api/personas")
    check("GET /api/personas 200, 25 rows", r.status_code == 200 and r.json().get("bundled_sample_n") == 25)
    r = client.post("/api/interview", json={"n": 10, "seed": 7})
    check("POST /api/interview 200", r.status_code == 200, str(r.status_code))
    if r.status_code == 200:
        body = r.json()
        check(
            "API interview ranking sums to 10",
            sum(x["count"] for x in body["objection_ranking"]) == 10,
        )
    r = client.get("/")
    check("GET / 200", r.status_code == 200, str(r.status_code))
    r = client.post("/api/interview", json={"n": 0})
    check("n=0 rejected with 400", r.status_code == 400, str(r.status_code))

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("ALL SMOKE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
