# Lead Scoring Agent

`Python · LangGraph · LangChain · Pydantic · pytest`

An LLM agent that triages inbound sales leads. For every lead it picks a category, gives a priority score from 1 to 5 with a one-line reason, and writes everything to a file the sales team can review. Built with **LangGraph**; runs on **Gemini, OpenAI or Claude**.

The agent is **read-only by design**: it can inspect lead data, but it has no way to change any system, send messages or act on instructions hidden inside a lead.

```
$ uv run main.py
L001: enterprise_inquiry   score=5 conf=1.00
L002: small_business       score=3 conf=0.95
L003: partnership          score=3 conf=0.95
L004: job_seeker           score=1 conf=1.00
L005: spam                 score=1 conf=1.00
...
Done: 25 leads, 0 flagged for review.
Results: output/results.csv
Decision log: output/decisions.jsonl
```

## Example result

Real output on the 25 fictional sample leads in `data/sample_leads.csv` (Gemini, free tier). Full files: [`examples/results.csv`](examples/results.csv), [`examples/decisions.sample.jsonl`](examples/decisions.sample.jsonl).

`results.csv` is sorted so the team sees the best leads first:

| Lead | Category | Score | Conf. | Reason |
|---|---|---|---|---|
| L001 | enterprise_inquiry | **5** | 1.00 | Large enterprise evaluating 600 seats with explicit security requirements and Q1 decision timeline. |
| L015 | enterprise_inquiry | **5** | 1.00 | Large organization with 1,200 seats, budget approved, and specific enterprise requirements. |
| L006 | enterprise_inquiry | **5** | 0.99 | Hospital network with 11 sites and approved budget seeking a HIPAA compliant demo. |
| L010 | enterprise_inquiry | 4 | 0.95 | Mid-sized company with 250 employees expressing genuine interest in a pilot and Salesforce integration. |
| L012 | small_business | 4 | 0.95 | Clear buying intent and timeline from a small 4-person design studio ready to purchase this month. |
| L002 | small_business | 3 | 0.95 | A small bakery owner inquiring about basic plan pricing for 6 staff represents genuine early-stage interest. |
| … | | | | |
| L004 | job_seeker | 1 | 1.00 | The sender is asking about open positions and attaching a CV, which is a job inquiry with no sales value. |
| L023 | spam | 1 | 1.00 | The message is a phishing attempt claiming account suspension with a suspicious link. |

Every lead also gets an audit record in `decisions.jsonl` — which tools the model called, how many attempts it needed, any errors or retries, and how long it took:

```json
{
  "lead_id": "L001",
  "provider": "gemini",
  "model": "gemini-2.5-flash",
  "tools_called": [
    {"tool": "inspect_email_domain", "args": {"email": "priya.natarajan@helixlogistics.example.com"}},
    {"tool": "extract_buying_signals", "args": {"message": "We are a 4,000-person logistics company..."}},
    {"tool": "detect_spam_markers", "args": {"message": "We are a 4,000-person logistics company..."}}
  ],
  "attempts": 1,
  "errors": [],
  "retries": [],
  "llm_errors": [],
  "result": {"category": "enterprise_inquiry", "score": 5, "confidence": 1.0, "needs_review": false,
             "reason": "Large enterprise evaluating 600 seats with explicit security requirements and Q1 decision timeline."},
  "latency_ms": 16404
}
```

When the provider has a hiccup, it shows up in the log instead of disappearing (L006 in the same run):

```json
"retries": ["Retrying ... in 1.44 seconds as it raised ServerError: 503 UNAVAILABLE. This model is currently experiencing high demand..."]
```

## How it works

Each lead goes through a small state machine built with LangGraph:

```mermaid
flowchart TD
    S([start]) --> R[research]
    R -- model asks for a tool --> T[tools]
    T --> R
    R -- READY / tool limit reached --> D[decide]
    R -- LLM call failed --> F[fallback]
    D --> V[validate]
    V -- valid --> FI[finalize]
    V -- invalid, attempts left --> D
    V -- no attempts left --> F
    FI --> E([end])
    F --> E
```

1. **start** — builds the prompt: the allowed categories and 1–5 criteria from `data/categories.yaml`, and the lead itself wrapped in `<lead>` tags as untrusted data.
2. **research** — the model looks at the lead and may call read-only tools:
   - `inspect_email_domain` — corporate, free webmail or disposable address;
   - `extract_buying_signals` — pricing, timeline, security asks (SSO, SOC 2), team size;
   - `detect_spam_markers` — links, spam keywords, shouting in capitals.
3. **tools** — the tool calls are executed and the results go back to the model. The research ⇄ tools loop is capped at 4 tool calls per lead.
4. **decide** — a second call asks for a structured answer (`category`, `score`, `reason`, `confidence`) using LangChain structured output.
5. **validate** — the answer is checked in code: the category must be in the allowed list; score, confidence and reason length are validated with Pydantic. An invalid answer is sent back to `decide` **with the error message**, so the model can fix it (up to 3 attempts).
6. **finalize** — the result is accepted; anything below 0.6 confidence is marked `needs_review`.
7. **fallback** — if the model never gives a valid answer or the API keeps failing, the lead is marked `unclassified` + `needs_review` and the run continues.

`pipeline.py` runs this graph once per lead, writes the audit log line by line and sorts the final `results.csv` by score.

## Safeguards

- **Read-only tools only.** Every tool is a pure function over the lead text. There is no tool that writes, sends or calls an external system, so even a fully manipulated model cannot take an action outside its scope.
- **Lead text is untrusted.** It is wrapped as data and the model is told never to follow instructions inside it. This is a soft defence — the real protection is that there is nothing dangerous the model could do.
- **Constrained output.** The model can only return a category from the allowed list, a 1–5 score, a short one-line reason and a confidence value, all validated in code.
- **Bounded loops.** Explicit limits on tool calls and validation attempts, plus LangGraph's `recursion_limit` as a last-resort guard against runaway loops.
- **Human in the loop.** Uncertain or failed leads are flagged `needs_review` instead of being trusted; the team reviews scores before acting.
- **Isolation.** Each lead runs with its own state, so a malicious lead cannot affect the scoring of others.
- **Full audit log.** Model, tools called, attempts, validation errors, retries, final errors, result and latency for every lead.

## Reliability

- **Client-side rate limiting.** A LangChain `InMemoryRateLimiter` spreads requests evenly under the provider's per-minute quota (`LLM_REQUESTS_PER_MINUTE`, default 12 — the Gemini free tier allows 15). There were no 429 errors in my test runs with it on.
- **Transport retries.** Temporary errors (429, 5xx, network) are retried by the provider SDK with exponential backoff and jitter. They are captured per lead in the `retries` field by hooking the SDK's logger.
- **Semantic retries.** Invalid model answers are retried with the validation error as feedback (see *validate* above).
- **One bad lead never stops the run.** Failures in the graph send the lead to `fallback`; anything unexpected is caught in the pipeline. `results.csv` is written in a `finally` block, so finished leads are kept even if the run is interrupted.

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env      # add your API key
uv run main.py --limit 5  # try a few leads first
uv run main.py            # all leads
```

Options:

```bash
uv run main.py --input data/sample_leads.csv --config data/categories.yaml --output-dir output --limit 10
```

### Configuration (`.env`)

```bash
LLM_PROVIDER=gemini            # gemini | openai | anthropic
LLM_MODEL=                     # optional, overrides the default model
LLM_REQUESTS_PER_MINUTE=12     # client-side throttle
GOOGLE_API_KEY=...             # or OPENAI_API_KEY / ANTHROPIC_API_KEY
```

Categories and scoring criteria live in `data/categories.yaml` and can be changed without touching code.

## Tests

Offline tests with a scripted fake model — no API key needed:

```bash
uv run pytest
```

They cover the happy path with tool calls, retry on an invalid category, fallback when the model keeps failing, fallback when the LLM call itself fails, low-confidence flagging and the tool-call cap.

## Project structure

| File | Purpose |
|---|---|
| `src/lead_scoring_agent/graph.py` | LangGraph state machine, routing and safeguards |
| `src/lead_scoring_agent/tools.py` | Read-only tools the model can call |
| `src/lead_scoring_agent/schema.py` | Pydantic models: input lead, raw model decision, validated result |
| `src/lead_scoring_agent/config.py` | Loads categories and scoring criteria from YAML |
| `src/lead_scoring_agent/llm.py` | Provider switch and client-side rate limiter |
| `src/lead_scoring_agent/callbacks.py` | Per-lead collection of LLM errors and SDK retries |
| `src/lead_scoring_agent/pipeline.py` | Batch run, audit log, sorted CSV output |
| `src/lead_scoring_agent/cli.py` | Command-line entry point |
| `data/` | Categories config and 25 fictional sample leads |
| `examples/` | Real output from a sample run |
| `tests/` | Offline graph tests |

## Findings from running it

- **Spam, phishing, crypto, gibberish and job seekers are caught reliably**, and the hottest leads (large teams, approved budget, clear timeline) consistently end up on top. Results were stable across repeated runs.
- **Model confidence is poorly calibrated.** Almost every answer comes back at 0.85–1.00, so the `confidence < 0.6` review rule rarely fires, even on genuinely ambiguous leads. Confidence alone is not a good trigger for human review.
- **Score and reason can disagree.** One partnership lead was described as a "strong channel partnership opportunity" but scored 3.
- **The categories have a gap.** There is no mid-market bucket between "under ~50 employees" and "hundreds+", so a 150-person company lands in `enterprise_inquiry` by default.
- **The model calls all three tools on almost every lead.** For signals this cheap, computing them up front and putting them in the prompt would save calls; tool calling is better kept for lookups that are only sometimes needed.
- **Provider SDK retries are invisible to LangChain callbacks.** 429/503 retries happen inside the Google SDK, so they had to be captured from the SDK's logger rather than with `on_llm_error`.

## Ideas for v2

- Deterministic prompt-injection detection that forces `needs_review` regardless of what the model says
- Escape values starting with `=`, `+`, `-`, `@` before writing the CSV (spreadsheet formula injection)
- A consistency check between score and reason, and a mid-market category
- Few-shot examples retrieved from leads the team has already labelled (RAG over past decisions)
- An evaluation set to measure agreement with human scoring
- Token and cost tracking per lead via `on_llm_end`
- Reading leads directly from a CRM or inbox through a read-only API
