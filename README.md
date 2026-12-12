# Support agent

A ReAct customer-support agent evaluated on [tau2-bench](https://github.com/sierra-research/tau2-bench), with guardrails, human approval before irreversible actions, and Phoenix tracing.

It reasons, calls a tool, reads the result and decides again. Before anything irreversible, such as cancelling an order, it stops and waits for a person.

| Question | Answer |
|---|---|
| Where does the human sit? | Between the guardrails and any irreversible action: [docs/HITL.md](docs/HITL.md) |
| What guardrails are there? | Plain-code checks on every tool call: [below](#how-the-agent-works) |
| What evals are there? | Task success, pass^k, tool accuracy, escalation rate: [docs/EVALS.md](docs/EVALS.md) |
| How are failures debugged? | Every step is traced to Phoenix, grouped by conversation |

## Quick start

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12 for you, and an [OpenRouter](https://openrouter.ai/) key.

```bash
uv sync
uv run python scripts/fetch_tau2_data.py   # 25 MB of benchmark data into ./data
cp .env.example .env                       # then fill in OPENROUTER_API_KEY and REVIEWER_API_KEY
uv run pytest                              # no model calls
```

Start the trace viewer (http://localhost:6006; the first start can take a minute), then the API in a second terminal:

```bash
uv run phoenix serve
uv run uvicorn support_agent.api.app:app
```

### Walk through an approval

Each chat message makes paid model calls, a few cents for the whole walkthrough. In a third terminal, ask for a cancellation:

```bash
curl -s localhost:8000/chat -H 'Content-Type: application/json' -d '{
  "domain": "retail",
  "message": "Please cancel order #W5918442, I no longer need it. My email is sofia.rossi2645@example.com."
}'
```

The agent looks up the order and asks for confirmation. Continue with the `thread_id` it returned:

```bash
THREAD=<thread_id>
curl -s localhost:8000/chat -H 'Content-Type: application/json' \
  -d "{\"thread_id\": \"$THREAD\", \"message\": \"Yes, please cancel it.\"}"
```

The status is now `pending_approval` and nothing has been cancelled. Switch to the reviewer's side:

```bash
KEY=$(grep '^REVIEWER_API_KEY=' .env | cut -d= -f2-)
curl -s localhost:8000/approvals -H "X-Reviewer-Key: $KEY"

REQUEST=<request.id from that list>
curl -s "localhost:8000/threads/$THREAD/approve" -H "X-Reviewer-Key: $KEY" \
  -H 'Content-Type: application/json' \
  -d "{\"request_id\": \"$REQUEST\", \"decision\": \"approve\", \"reviewer\": \"sam\"}"
```

The order is cancelled and the agent tells the customer. Use `"decision": "deny"` with a `reason` to see the other path. The same endpoints are at http://127.0.0.1:8000/docs. Restarting the API resets the sample database.

## How the agent works

```mermaid
graph LR
  start([customer message]) --> agent
  agent -->|reply| done([reply to customer])
  agent -->|tool call| guardrails
  guardrails -->|refused, with reason| agent
  guardrails -->|irreversible| approval
  guardrails -->|safe| tools
  approval -->|approved or edited| tools
  approval -->|denied, with reason| agent
  tools --> agent
```

**Guardrails** run on every tool call and are plain code, not a model:

| Rule | Refuses |
|---|---|
| `malformed_call`, `unknown_tool`, `invalid_arguments` | calls that do not match the tool's schema |
| `one_call_at_a_time` | several calls at once, which policy forbids |
| `customer_not_identified` | any write before a lookup has identified the customer |
| `record_not_checked` | writes to an order or reservation the agent has not looked up |
| `wrong_customer` | writes to anyone but the first customer identified |
| `repeated_write`, `repeated_call` | repeating a finished write, or a third identical call with nothing changed |
| `step_limit` | more than 25 model calls per customer message; hands over to a human agent |

Replaying tau2's reference solutions for all 278 tasks triggers none of the call-checking rules (`tests/test_guardrails.py`).

**Approval** is needed for irreversible actions. `APPROVAL_MODE` picks who decides: `human` pauses the graph until a person approves, denies or edits the call; `policy_judge` asks a second model and denies if the answer is unclear; `always` and `deny` are baselines for evals.

**Traces** have emails, phone numbers, card numbers and labelled birth dates masked. Names and street addresses are not masked.

## Run the benchmark

This makes paid OpenRouter calls.

```bash
uv run python -m support_agent.bench.run --domain retail --num-tasks 3 --trials 2
```

Use `--task-ids` to pick tasks and `--approval` to choose who signs off (`policy_judge` by default). Results go to `results/<run>/results.json`. Start Phoenix first to get traces; each conversation is one session.

tau2 plays the customer and scores the result. Its default grading models (`gpt-5.4-mini` and `gpt-5.5`) are called through OpenRouter, so no OpenAI key is needed.

## Results so far

A small baseline: 88% of 25 scored conversations passed (95% interval 63% to 97%), with pass^2 of 82%, at about $0.09 each. Five telecom conversations are missing because API credit ran low. See [docs/EVALS.md](docs/EVALS.md) for the breakdown, the failures and what it does not show.

## Deployment

There is a Dockerfile, a Compose file, a Cloud Run script and an optional Temporal workflow. They have been checked but not run in Docker or the cloud. See [docs/DEPLOY.md](docs/DEPLOY.md) for what was tested and what to fix before real use.

## MCP tool server

Each tau2 domain (`retail`, `airline`, `telecom`) runs as its own MCP server, over stdio by default or HTTP:

```bash
uv run python -m support_agent.mcp_server.server --domain retail --transport http
```

It serves `http://127.0.0.1:8100/mcp/`. The database is in memory, so restarting resets it. There is no authentication; keep it on a private host.

Every write tool is classified in `src/support_agent/domains.py`. A write is **irreversible**, and needs sign-off, if it moves money or the agent cannot undo it with its own tools.
