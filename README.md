# Virtual Customer Research — Nemotron Personas Korea

Ask 1,000 virtual Korean customers **why they would NOT buy** — before
you launch. Built on NVIDIA's
[nvidia/Nemotron-Personas-Korea](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Korea)
dataset: 1 million synthetic personas grounded in real Korean
demographics (KOSIS, Supreme Court, National Health Insurance Service,
Korea Rural Economic Institute, NAVER Cloud).

The method comes from a Threads post by
[@miniminim71](https://www.threads.com/share/BAbhe-nWX5): paired with a
low-cost LLM like Claude Haiku, 1M personas enable (1) pre-launch
interviews asking 1,000 virtual customers why they would NOT buy,
(2) ad-copy A/B test simulation by customer segment, (3) finding
purchase drop-off factors on a product detail page, and (4) product
improvement from anticipated negative reviews. The core insight:
**objections reveal flaws better than positive answers** — ask
"왜 구매하지 않을 건가요?" instead of "왜 구매할 건가요?".

One interview run produces all four outputs.

## First time here? Start here

This app takes about **5 minutes** to try, and the default mode needs
**nothing but Python** — no API keys, no GPU, no downloads, no network.
You will end up with a small web page that interviews 20 virtual
Korean customers about a product and shows you why they would not buy
it, which ad copy wins by segment, where buyers drop off the detail
page, and what the negative reviews would look like.

**You need:** Python 3.10 or newer (3.12 recommended), `git`, and a
terminal. Check with `python3 --version`.

**Step 1 — get the code:**

```bash
git clone https://github.com/jeonck/virtual-customer-research.git
cd virtual-customer-research
```

**Step 2 — install:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Step 3 — run it:**

```bash
python -m app.cli serve        # open http://localhost:8000
```

**What you will see:** a form prefilled with a fictional demo product
(밥상연구소 밀키트 정기배송 — a meal-kit subscription, clearly labelled
fictional). Press the run button and you get: an objection ranking
("가격이 부담돼요" first, probably), segment tables by age band and
region, an ad-copy A/B result, drop-off factors, predicted negative
reviews, and a few interview excerpts.

**What to try next:**

- Replace the product with your own (name, description, price, target)
  and run again — the objections change with the product.
- Ask from the terminal instead:
  `python -m app.cli interview --n 20 --json result.json`
- Check the quality: `python scripts/smoke_test.py`,
  `python scripts/eval.py`
- Go live: set `ANTHROPIC_API_KEY` and run with `VCR_MODE=live` —
  Claude Haiku interviews a fresh sample streamed from Hugging Face.

**If something goes wrong:**

| What you see | What it means | What to do |
| --- | --- | --- |
| `Live mode needs ANTHROPIC_API_KEY` | You asked for live mode without a key | Set the key (see `.env.example`) or run in demo mode |
| Port 8000 is already in use | Something else uses the port | `python -m app.cli serve --port 8001` |
| `pip install` fails | Usually the Python version or a stale venv | Check `python3 --version` (needs 3.10+), use a fresh `.venv` |
| Results look "too neat" | They are — demo mode is a template engine | That is by design; read "Honesty" below |

If you are still stuck, run `python scripts/smoke_test.py` — it needs
no keys and no downloads, and its output shows exactly which step fails.

## How it works

```
product (yours, or the fictional demo product)
        │
        ▼
personas: 25 real bundled rows (demo) ── or a fresh live sample
        │   streamed from Hugging Face (live, rows API only)
        ▼
interview: "왜 구매하지 않을 건가요?"
  demo → transparent template engine (app/engine.py, rules documented)
  live → Claude Haiku 5.5 answers in each persona's voice
        │
        ▼
one run → objection ranking + segments + ad-copy A/B
          + drop-off factors + predicted negative reviews
```

**Two modes.** Demo (default) interviews the bundled sample with a
rule/template engine — deterministic, explainable, no network. Live
streams a fresh sample from the dataset (rows API at random offsets;
the 4.2 GB dataset is never downloaded) and calls Claude Haiku
(`claude-haiku-5-5`) once per persona.

## The dataset (verified 2026-12-03)

`nvidia/Nemotron-Personas-Korea`, released 2026-04-20 by NVIDIA,
version 1.0, built with NeMo Data Designer (probabilistic graphical
model + Gemma-4-31B) from official Korean statistics. **License:
CC BY 4.0** — free for commercial and non-commercial use, with
attribution. The bundled sample (25 rows) is a verbatim field subset
with attribution; see `data/sample_personas.json` provenance for
exactly which fields were kept and dropped.

| Fact | Value |
| --- | --- |
| Rows | 1,000,000 (single `train` split) |
| Personas | 7M (1M records × 7 narrative types) |
| Fields | 26 (7 persona narratives + 6 attributes + 12 demographic/geographic + 1 uuid) |
| Size | 4.2 GB total (2.0 GB download) |
| Age range | 19–99 (adults only) |
| Coverage | 17 provinces, 252+ districts, 2,000+ occupations, ~209,000 unique names |
| Language | Korean |
| All data | Fully synthetic; any resemblance to real persons is coincidental |

**Demographic fields the app uses for segments:**
`sex`, `age`, `marital_status`, `family_type`, `housing_type`,
`education_level`, `bachelors_field`, `occupation`, `district`,
`province`. **There is NO income field in this dataset** — the app
never segments by income; segments are age band, region (수도권 vs
비수도권), education, family type and occupation.

**General Nemotron Personas context:** Korea is one edition of
NVIDIA's Nemotron-Personas collection, alongside the US, Japan, India,
Singapore (with AI Singapore), Brazil (with WideLabs) and France (with
Pleias).

## The demo product (fictional)

The default product is **invented for the demo and labelled fictional
everywhere**: "밥상연구소 밀키트 정기배송" — a meal-kit subscription,
3×/week, 2 servings, ₩59,000/month, target: busy 30–40s dual-income
households. Replace it with your own product in the UI or CLI; the
engine adapts (price, servings and frequency feed the objection rules).

## Honesty — read this before trusting any output

- **Demo mode is a template engine, not an LLM and not a survey.**
  Each "answer" is computed from the persona's own attributes with
  documented rules (`app/engine.py`). It shows which objections your
  product's attributes *would* trigger for which kinds of customers —
  a hypothesis generator, not a measurement.
- **Live mode is an LLM role-playing a persona, not a real consumer.**
  Claude Haiku answers in the persona's voice; that is still synthetic
  opinion. Treat it as a cheap way to surface hypotheses before real
  user research, never as a substitute for it.
- **25 bundled rows are a demo sample, not Korea.** They cover ages
  19–84, 11 provinces and many occupations, but they are 25 of 1M rows.
  Live mode streams a fresh sample each run.
- **Ad-copy A/B is a simulation** (affinity scores from persona
  attributes), not measured click or purchase data.

## What was actually verified here (2026-12-03)

On a CPU-only VM with no API keys and no GPU:

- Dataset facts above were read from the dataset card and the
  Hugging Face datasets-server API (schema, 1M rows, CC BY 4.0).
  25 bundled rows were fetched from the rows API at offsets 0, 150000,
  400000, 600000, 900000 and stored verbatim (field subset, documented).
- Claude Haiku 5.5 API id `claude-haiku-5-5` verified against
  Anthropic's migration guide (fixed id, no date suffix; $0.10/$0.50
  per 1M input/output tokens, short context).
- `scripts/smoke_test.py` passes: 25 rows load with all required
  fields; demo interview (n=20) produces all four outputs; ranking
  counts sum to N; segment breakdowns sum to their totals; every
  interview references its persona's attributes; A/B scores in 0–10;
  3–5 reviews, stars 1–2, grounded in top objections; API endpoints
  answer (`/api/health`, `/api/personas`, `POST /api/interview`,
  `GET /` 200).
- `scripts/eval.py` passes: same inputs produce byte-identical output;
  count invariants hold at n=10/20/25. The bundled rows were verified
  against the source dataset by hand at sampling time (each row fetched
  from the rows API at its offset; uuid/age/province/occupation
  match). The automated `--verify-source` re-fetch is a convenience
  for machines with working egress — on this VM, Python HTTP egress to
  datasets-server times out (curl/browser work fine), so the step
  reports SKIP instead of failing when no row can be fetched.

## What was NOT verified here

- **No live LLM interview was executed.** There is no Anthropic API
  key on this VM, so the Haiku prompt, JSON parsing and keyword
  fallback were written and import-checked but never run against the
  real API.
- **No live Hugging Face sampling was executed from the app code.**
  The rows API was used by hand to fetch the bundled sample; the app's
  `fetch_live_sample` (random offsets via httpx) is untested against
  the live endpoint.
- **No real consumer validation.** Nothing here proves the objections
  predict real purchase behaviour — that needs real users.

## Layout

```
app/
  config.py       settings from env + the fictional demo product
  personas.py     Persona dataclass, bundled sample, live HF sampling
  engine.py       demo template interview + aggregation + A/B + reviews
  llm.py          Claude Haiku live interviews (claude-haiku-5-5)
  interview.py    orchestration: one run -> all four outputs
  api.py          FastAPI app + static UI
  cli.py          python -m app.cli interview | serve
static/index.html Korean-first UI with EN toggle
data/sample_personas.json  25 real rows (field subset) + provenance
scripts/
  smoke_test.py   no keys, no downloads: sample -> interview -> API
  eval.py         determinism + count invariants + --verify-source
```

## Eval

```bash
python scripts/smoke_test.py
python scripts/eval.py                 # local checks only
python scripts/eval.py --verify-source # also re-fetch rows from HF
                                        # (needs working egress; SKIPs
                                        #  cleanly when unreachable)
```

## 빠른 시작 (Korean)

**5분이면 됩니다.** 기본값은 **데모 모드**입니다. API 키, 다운로드,
네트워크 없이 바로 동작하고, 번들로 들어 있는 실제 페르소나 25명의
속성에서 템플릿으로 인터뷰를 생성합니다.

```bash
git clone https://github.com/jeonck/virtual-customer-research.git
cd virtual-customer-research
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.cli serve   # http://localhost:8000 접속
```

**필요한 것:** Python 3.10 이상(3.12 권장), `git`, 터미널.
`python3 --version`으로 확인하세요.

**처음 해볼 것:** 기본 가상 제품(밥상연구소 밀키트 정기배송)으로 한 번
실행해 보고, 이의 순위를 확인한 뒤, 본인 제품으로 바꿔서 다시
실행해 보세요. 제품이 바뀌면 이의도 바뀝니다.

**막히면:** 라이브 모드에서 키 오류가 나면 `ANTHROPIC_API_KEY`를
설정하거나 데모 모드로 실행하세요. 8000번 포트가 차 있으면
`python -m app.cli serve --port 8001`로 바꾸고, 설치가 안 되면
Python 버전부터 확인하세요. `python scripts/smoke_test.py`는 키 없이
돌아가고 어느 단계에서 막히는지 그대로 보여줍니다.

**정직한 안내:** 데모 결과는 템플릿 생성입니다. 실제 LLM 답변이
아니고, 실제 소비자 의견도 아닙니다. 출시 전 가설을 세우는 용도로
쓰고, 구매 여부는 실제 사용자에게 확인하세요. 자세한 검증 범위는 위
"What was actually verified" 절을 보세요.
