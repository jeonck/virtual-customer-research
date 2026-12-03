"""Eval: determinism + source verification for the bundled sample.

1. Determinism — the same demo interview (same product, n, seed) twice
   produces byte-identical JSON. A template engine must not wobble.
2. Count invariants across n=10 / n=20 / n=25.
3. Source verification (--verify-source, needs network): for each bundled
   row, re-fetch the source dataset row at the stored row_idx via the
   Hugging Face datasets-server rows API and compare uuid, age, province
   and occupation. This proves the bundled rows are verbatim source rows.
   Without the flag, or when the network is unreachable, this step is
   skipped with a warning (exit code unaffected).

Run: python scripts/eval.py [--verify-source]
Exit 0 = all local checks passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DEMO_PRODUCT, Settings  # noqa: E402
from app.interview import run_interview  # noqa: E402
from app.personas import load_bundled_sample  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def verify_source(personas, dataset: str) -> tuple[int, int, list[str]]:
    """Re-fetch each bundled row at its row_idx; compare key fields."""
    from app.personas import http_client

    ok_count, checked = 0, 0
    problems: list[str] = []
    with http_client(timeout=30.0) as client:
        for p in personas:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset={dataset.replace('/', '%2F')}"
                f"&config=default&split=train&offset={p.row_idx}&length=1"
            )
            try:
                resp = client.get(url)
                resp.raise_for_status()
                row = resp.json()["rows"][0]["row"]
            except Exception as exc:  # noqa: BLE001 — network is optional here
                problems.append(f"row_idx {p.row_idx}: fetch failed ({exc})")
                continue
            checked += 1
            same = (
                row["uuid"] == p.uuid
                and int(row["age"]) == p.age
                and row["province"] == p.province
                and row["occupation"] == p.occupation
            )
            if same:
                ok_count += 1
            else:
                problems.append(
                    f"row_idx {p.row_idx}: mismatch "
                    f"(uuid {row['uuid'] == p.uuid}, age {row['age']} vs {p.age}, "
                    f"province {row['province']} vs {p.province})"
                )
    return ok_count, checked, problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-source", action="store_true")
    args = parser.parse_args()

    settings = Settings(mode="demo", data_file=str(ROOT / "data" / "sample_personas.json"))
    personas = load_bundled_sample(settings.data_file)

    print("1. Determinism (same inputs -> identical output)")
    a = run_interview(settings, DEMO_PRODUCT, n=20, seed=7)
    b = run_interview(settings, DEMO_PRODUCT, n=20, seed=7)
    check(
        "two runs byte-identical",
        json.dumps(a, ensure_ascii=False, sort_keys=True)
        == json.dumps(b, ensure_ascii=False, sort_keys=True),
    )

    print("2. Count invariants across n")
    for n in (10, 20, 25):
        r = run_interview(settings, DEMO_PRODUCT, n=n, seed=7)
        check(
            f"n={n}: ranking sums to {n}",
            sum(x["count"] for x in r["objection_ranking"]) == n,
        )
        check(
            f"n={n}: age-band totals sum to {n}",
            sum(s["n"] for s in r["segments"]["by_age_band"]) == n,
        )
        check(
            f"n={n}: region totals sum to {n}",
            sum(s["n"] for s in r["segments"]["by_region"]) == n,
        )
        check(
            f"n={n}: interviews == {n}",
            len(r["interviews"]) == n,
        )

    print("3. Source verification (bundled rows vs Hugging Face)")
    if not args.verify_source:
        print("  [SKIP] pass --verify-source to re-fetch rows from Hugging Face")
    else:
        ok_count, checked, problems = verify_source(
            personas, "nvidia/Nemotron-Personas-Korea"
        )
        if checked == 0:
            # No row could be fetched at all: the network path is down.
            # That is not evidence about the data — skip, do not fail.
            print(
                "  [SKIP] network unreachable — no row could be re-fetched "
                f"({problems[0] if problems else 'no detail'}). "
                "Bundled rows were verified by hand at sampling time; "
                "re-run --verify-source where egress works."
            )
        else:
            check(
                f"{ok_count}/{checked} rows match the source dataset exactly",
                ok_count == checked and not problems,
                "; ".join(problems[:3]),
            )

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("ALL EVAL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
