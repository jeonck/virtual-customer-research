"""CLI: run a virtual-customer interview, or serve the web UI.

Usage:
    python -m app.cli interview [--n 20] [--seed 7] [--json out.json]
    python -m app.cli serve [--host 0.0.0.0] [--port 8000]

Demo mode (default) needs nothing but Python. Live mode
(VCR_MODE=live) needs ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import sys

from app.config import Settings
from app.interview import run_interview


def cmd_interview(settings: Settings, n: int, seed: int, out: str | None) -> int:
    result = run_interview(settings, n=n, seed=seed)
    product = result["product"]
    print(f"제품: {product['name']} ({product['price_label']}, 가상 제품)")
    print(f"모드: {result['mode']} (생성: {result['generated_by']})")
    print(f"인터뷰한 가상 고객: {result['n_personas']}명")
    print()
    print("왜 안 살 건가요? — 상위 이의:")
    for r in result["objection_ranking"]:
        bar = "█" * r["count"]
        print(f"  {r['label']:28s} {r['count']:2d}명 ({r['share']:.0%}) {bar}")
    print()
    ab = result["ab_test"]["overall"]
    print(
        f"광고 카피 A/B: A 평균 {ab['mean_a']} vs B 평균 {ab['mean_b']} "
        f"→ 승자: {ab['winner']}"
    )
    print()
    print("상세페이지 이탈 요인:")
    for d in result["dropoff_factors"]:
        print(f"  - {d['title']} ({d['share']:.0%}): {d['detail']}")
    print()
    print("예상 부정 리뷰:")
    for rv in result["negative_reviews"]:
        print(f"  ★{rv['stars']} {rv['title']} — {rv['persona_label']}")
        print(f"    {rv['body']}")
    print()
    print(result["honesty_note"])
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n전체 결과 저장: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app.cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_iv = sub.add_parser("interview", help="Run one interview round.")
    p_iv.add_argument("--n", type=int, default=20)
    p_iv.add_argument("--seed", type=int, default=7)
    p_iv.add_argument("--json", default=None, help="Write full result JSON here.")

    p_serve = sub.add_parser("serve", help="Serve the FastAPI app.")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    print(f"Mode: {settings.mode} (VCR_MODE / auto-detected)")

    if args.command == "interview":
        return cmd_interview(settings, args.n, args.seed, args.json)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("app.api:app", host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
