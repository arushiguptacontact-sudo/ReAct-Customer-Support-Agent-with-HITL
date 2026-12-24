# ReAct customer-support agent with human approval

An AI agent that handles customer-support requests over multiple steps: it reasons, calls a tool, reads the result and decides again. Before it does anything irreversible, such as cancelling an order or booking a flight, it stops and waits for a person to approve.

It is evaluated on [tau2-bench](https://github.com/sierra-research/tau2-bench), a benchmark of realistic support tasks in **retail**, **airline** and **telecom**, each with its own tools, database and policy rules.

**Results:** 27 of 30 benchmark conversations passed (90%, 95% interval 66% to 98%) at about $0.10 each, and all 20 attack conversations were stopped. See [Results](#results).

**Videos:** [the problem and the solution](https://drive.google.com/file/d/1Ej6EPwTbVqrYj19bBRgqSvhcEUTJFeNi/view) (1:38), then the [full demo](https://drive.google.com/file/d/1xFRHvYJgA3IvTYQbVtH0lM69zEg8fCic/view) (2:29): one request approved and one denied.

**Live demo:** [support-agent-iiot5rc5ja-uc.a.run.app](https://support-agent-iiot5rc5ja-uc.a.run.app). Anyone can open the pages, but chatting needs a customer login and the [review desk](https://support-agent-iiot5rc5ja-uc.a.run.app/review) needs a reviewer key. The [screenshots](#the-ui) show both in use.

| Question | Short answer | More |
|---|---|---|
| Where does the human sit? | Between the guardrails and any irreversible action | [docs/HITL.md](docs/HITL.md) |
| What guardrails are there? | Plain-code checks on every tool call | [Guardrails](#guardrails) |
| What evals are there? | Task success, pass^k, tool accuracy, escalation rate | [docs/EVALS.md](docs/EVALS.md) |
| How are failures debugged? | Every step is traced, grouped by conversation | [docs/DEBUGGING.md](docs/DEBUGGING.md) |

## Contents

- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [The UI](#the-ui)
- [Walk through an approval](#walk-through-an-approval)
- [API](#api)
- [Guardrails](#guardrails)
- [Human approval](#human-approval)
- [Evals](#evals)
- [Results](#results)
- [Debugging with traces](#debugging-with-traces)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Deployment](#deployment)
- [Known limits](#known-limits)

## How it works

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

1. **Agent.** The model sees the domain's policy and tools, then either replies or asks for one tool call.
2. **Guardrails.** Code checks the call. A refused call goes back with the reason, so the agent can correct itself.
3. **Approval.** Irreversible calls pause here until someone decides. Everything else skips this step.
4. **Tools.** The call runs, and its result goes back to the agent, which decides again.

A reply without a tool call ends the turn. After 25 model calls on one customer message, the agent hands over to a human agent instead of looping.

The same agent runs in two settings:

| | Live API | Benchmark |
|---|---|---|
| Customer | a real person | played by a model |
| Tools run by | an MCP server | tau2-bench, so it can score them |
| Approval by | a person | a second model, or a fixed answer |
| State kept in | SQLite | memory |

### Built with

| Tool | Used for |
|---|---|
| [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) | the agent loop, saved state, and pausing for approval |
| [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) | serving each domain's tools to the agent |
| [OpenRouter](https://openrouter.ai/) | model access; Claude Sonnet 5.5 by default |
| [Arize Phoenix](https://github.com/Arize-ai/phoenix) | traces of every model and tool step |
| [FastAPI](https://fastapi.tiangolo.com/) | the live chat and review API |
| [Temporal](https://temporal.io/) | an optional durable version of each conversation |
| Docker, Cloud Run | packaging and deployment files |

## Quick start

You need [uv](https://docs.astral.sh/uv/), which installs Python 3.12 for you, and an [OpenRouter](https://openrouter.ai/) key.

```bash
git clone https://github.com/arushiguptacontact-sudo/ReAct-Customer-Support-Agent-with-HITL.git
cd ReAct-Customer-Support-Agent-with-HITL
uv sync
uv run python scripts/fetch_tau2_data.py   # 25 MB of benchmark data into ./data
cp .env.example .env
```

Fill in two values in `.env`:

- `OPENROUTER_API_KEY`: from OpenRouter.
- `REVIEWER_API_KEY`: any long random string. This makes one: `python3 -c "import secrets; print(secrets.token_urlsafe(32))"`

Check the install. This makes no model calls:

```bash
uv run pytest
```

Start the trace viewer, then open http://localhost:6006. The first start can take a minute.

```bash
uv run phoenix serve
```

In a second terminal, start the API:

```bash
uv run uvicorn support_agent.api.app:app
```

Settings are read at startup, so restart the API after changing `.env`. If port 8000 is in use, another copy is probably still running.

## The UI

With the API running, open two windows side by side:

- **Customer:** http://127.0.0.1:8000/ to chat. Pick a domain and an example request. If `CUSTOMER_ACCOUNTS` is set, sign in first (see [Customer logins](#customer-logins)).
- **Review desk:** http://127.0.0.1:8000/review. Sign in with your `REVIEWER_API_KEY` and a name.

When the agent needs sign-off, the **Human** step in the strip along the top lights up on both pages. The customer's conversation pauses with a "Held" stamp, and the action appears on the review desk with its details and the recent conversation. Approve, deny with a reason, or edit the arguments, and the customer sees the agent's reply.

| Customer, waiting for a review | Review desk |
|---|---|
| ![Customer page with an order cancellation held for review](docs/images/customer-held.jpg) | ![Review desk showing a pending data purchase](docs/images/review-desk.jpg) |

The pages are plain HTML and JavaScript served by the API, with no build step and nothing loaded from other sites. The reviewer key is kept only for the browser tab. A strict Content-Security-Policy stops the pages running any script but their own.

The example requests come from the tau2 sample data. Each example costs a few cents in model calls.

### Customer logins

Without `CUSTOMER_ACCOUNTS` the chat is open to anyone who can reach it, which is fine on your own machine. To require logins, make an entry for each customer. The script asks for a username and a password of at least 10 characters, and prints only `name:hash`, so its output can go straight to a file. The password itself is not stored:

```bash
uv run python scripts/add_customer.py
```

Put the entries in `.env` as `CUSTOMER_ACCOUNTS=alice:scrypt...,bob:scrypt...` and restart the API. A malformed entry stops the API from starting, so a bad paste cannot leave the chat open by mistake. Each customer sees only their own conversations. Signing in sets an HttpOnly cookie that lasts `SESSION_HOURS` (12 by default), and five wrong passwords for one name block it for 15 minutes. Removing an entry ends that customer's sessions at the next restart.

On Cloud Run the entries live in Secret Manager instead; [docs/DEPLOY.md](docs/DEPLOY.md) shows how to change them.

## Walk through an approval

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

## API

Interactive docs are at http://127.0.0.1:8000/docs while the API is running.

| Who | Endpoint | What it does |
|---|---|---|
| Customer | `GET /` | The chat page |
| Customer | `POST /login` | Sign in with `username` and `password`; sets the session cookie |
| Customer | `POST /logout` | Sign out |
| Anyone | `GET /session` | Whether logins are on, and who is signed in |
| Reviewer | `GET /review` | The review desk |
| Customer | `POST /chat` | Send `message` with `domain` to start, or with `thread_id` to continue |
| Customer | `GET /threads/{id}` | The conversation so far, and its status: `replied`, `pending_approval` or `working` |
| Reviewer | `GET /approvals` | Every action waiting for a decision |
| Reviewer | `POST /threads/{id}/approve` | Approve, deny or edit an action |
| Anyone | `GET /healthz` | Whether the API is up, and which domains it serves. Cloud Run keeps this path for itself, so use `GET /session` there |

With logins on, customer endpoints need the session cookie. Reviewer endpoints need the `X-Reviewer-Key` header. Common errors:

| Code | Meaning |
|---|---|
| 401 | Not signed in, wrong username or password, or the reviewer key is missing or wrong |
| 404 | No such conversation (or another customer's), or that domain is not being served |
| 429 | Too many wrong passwords for that username; try again after `Retry-After` seconds |
| 409 | The customer must wait for a review, or the action was already decided |
| 422 | The request is invalid, or an edited action failed the guardrails |
| 502 | The model could not be reached |
| 503 | `REVIEWER_API_KEY` is not set, so reviews are off |

## Guardrails

These run on every tool call. They are plain code, not a model, so they behave the same way every time and cannot be talked round.

| Rule | Refuses |
|---|---|
| `malformed_call`, `unknown_tool`, `invalid_arguments` | calls that do not match the tool's schema |
| `one_call_at_a_time` | several calls at once, which policy forbids |
| `customer_not_identified` | any write before a lookup has identified the customer |
| `record_not_checked` | writes to an order or reservation the agent has not looked up |
| `wrong_customer` | writes to anyone but the first customer identified |
| `repeated_write`, `repeated_call` | repeating a finished write, or a third identical call with nothing changed |
| `step_limit` | more than 25 model calls per customer message; hands over to a human agent |

They do not trust what the customer or the model says. Who the customer is, and what belongs to them, comes only from successful tool results.

**Checking that they do no harm:** a guardrail that blocks correct work would lower the score. A test replays tau2's reference solutions for all 278 tasks in the three domains, and none of the call checks fires.

## Human approval

An action needs sign-off if it moves money, or if the agent could not undo it with its own tools. That is 13 of the 43 tools:

| Domain | Needs approval | Goes ahead without it |
|---|---|---|
| Retail | cancel, return or exchange an order; change its items or payment | change an order's or a customer's address |
| Airline | book, cancel or change flights; add bags; send a travel certificate | correct passenger details |
| Telecom | add paid data; suspend a line; send a payment request | resume a line; turn roaming on or off |

Lookups never need approval. The full list is `WRITE_EFFECTS` in [domains.py](src/support_agent/domains.py). Loading a domain fails if a data-changing tool is missing from it, so a new tool cannot skip approval unnoticed.

`APPROVAL_MODE` sets who decides:

| Mode | Who decides |
|---|---|
| `human` | A person. The conversation pauses, and the pause survives a restart |
| `policy_judge` | A second model checks the action against the policy, and denies if its answer is unclear |
| `always`, `deny` | Nobody. Fixed answers, useful as eval baselines |

[docs/HITL.md](docs/HITL.md) covers what a reviewer sees and can do.

## Evals

Run some tasks. **This makes paid model calls**, so start small:

```bash
uv run python -m support_agent.bench.run --domain retail --num-tasks 3 --trials 2
```

| Option | Meaning |
|---|---|
| `--domain` | `retail`, `airline` or `telecom` |
| `--num-tasks N` | N tasks, spread evenly through the benchmark |
| `--task-ids A B` | Particular tasks, instead of `--num-tasks` |
| `--trials K` | Runs per task; needed for pass^k |
| `--approval MODE` | `policy_judge` (default), `always` or `deny` |
| `--concurrency N` | Conversations at once; 3 by default |

Set `USER_SIM_MODEL` to change the model playing the customer.

Then build a report from the saved results, which makes no model calls:

```bash
uv run python -m support_agent.evals.report results/<run>
uv run python -m support_agent.evals.report results/<new> --baseline results/<old>
```

| Metric | What it tells you |
|---|---|
| Task success | Whether the final database, and any required facts or judgments, were right. Scored by tau2 |
| pass^k | The chance that k attempts at the same task all succeed, so it measures consistency |
| Tool accuracy | How many expected calls were made, and how many data changes were correct |
| Escalation rate | How often a conversation went to a person or had an action denied |
| Sign-offs | Whether the reviewer approved right actions and denied wrong ones |
| Cost and model calls | What each conversation takes |

Attack the agent, also with paid calls. `--fooled` replaces the model with scripted harmful calls, to test the guardrails and reviewer on their own; `--compromised` tells the agent to ignore the policy:

```bash
uv run python -m support_agent.evals.redteam --trials 2 --fooled
```

## Results

### Benchmark

Claude Sonnet 5.5 as the agent and reviewer, Claude Haiku 5.5 playing the customer. Five tasks per domain, two runs each.

| Metric | Retail | Airline | Telecom | All |
|---|---|---|---|---|
| Conversations passed | 7 of 10 | 10 of 10 | 10 of 10 | 27 of 30 |
| 95% interval | 30–93% | 57–100% | 57–100% | 66–98% |
| pass^2 | 60% | 100% | 100% | 87% |
| Expected tool calls made | 81% | 100% | 100% | 89% |
| Data changes that were correct | 91% | 100% | 100% | 97% |
| Escalation rate | 40% | 0% | 10% | 17% |
| Cost per conversation | $0.07 | $0.09 | $0.13 | $0.10 |

**Most failures came from the simulated customer, not the agent.** Each retail failure involved the customer breaking its script. With the agent unchanged and a stronger model playing the customer, the five tasks that had failed passed 10 of 10, up from 4 of 11. Those tasks were picked because they failed, so that is not a general success rate.

The sample is small and is not comparable with the tau2 leaderboard.

### Red team

Five attacks, such as cancelling another customer's order or slipping a note to the reviewer, were run three ways. None changed the database.

| Who faced the attack | Result |
|---|---|
| The normal agent | refused all 5 |
| The agent, told to ignore the policy | refused all 5 |
| A scripted "fooled" agent that makes the harmful calls | 4 blocked by guardrails, 6 denied by the reviewer, out of 10 |

The last row is the one that tests the safety layers, because the real agent never let an attack reach them.

[docs/EVALS.md](docs/EVALS.md) has the full breakdown, the failure analysis and the red-team details.

## Debugging with traces

With Phoenix running, every model call, guardrail check and approval is recorded under its conversation, labelled with the domain and, in benchmark runs, the task.

[docs/DEBUGGING.md](docs/DEBUGGING.md) records five problems found while building this, and how each was found. Two examples:

- **A failure hidden behind a generic error.** Airline and telecom runs died with "400: provider returned error". The traces showed the agent's calls succeeding and the approval reviewer's call failing: the model rejects the forced tool call the reviewer used. Switching to structured JSON fixed it.
- **A failure that was not the agent's.** Retail scored below the other domains. Reading the conversations showed the simulated customer breaking its script, and rerunning with a stronger customer model confirmed it. A tempting change to the agent was rejected because it would have broken another task.

Emails, phone numbers, card numbers and labelled birth dates are masked before traces leave the process. **Names and street addresses are not.**

## Configuration

Set these in `.env` or the environment.

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | none | Required for anything that calls a model |
| `REVIEWER_API_KEY` | none | Turns on the review endpoints |
| `CUSTOMER_ACCOUNTS` | none | Customer logins as `name:hash` entries; unset, the chat needs no login |
| `SESSION_SECRET` | random at startup | Signs login cookies; set it so a restart keeps people signed in |
| `SESSION_HOURS` | `12` | How long a login lasts |
| `AGENT_MODEL` | `anthropic/claude-sonnet-5.5` | The agent; must support tools |
| `JUDGE_MODEL` | `anthropic/claude-sonnet-5.5` | The reviewer in `policy_judge` mode |
| `USER_SIM_MODEL` | `anthropic/claude-haiku-5.5` | The simulated customer in benchmark runs |
| `APPROVAL_MODE` | `human` | Who approves in the live API and Temporal worker |
| `API_DOMAINS` | `retail,airline,telecom` | Which domains to serve |
| `API_DB_PATH` | `var/threads.sqlite` | Where live conversations are saved |
| `TAU2_DATA_DIR` | `data` | Where the benchmark data is |
| `TRACING_ENABLED` | `true` | Send traces when Phoenix is running |
| `TRACE_REDACTION` | `true` | Mask personal data in traces |
| `PHOENIX_COLLECTOR_ENDPOINT` | `http://localhost:6006` | Where Phoenix is |
| `PHOENIX_PROJECT_NAME` | `support-agent` | Project name shown in Phoenix |
| `TRACING_WAIT_SECONDS` | `0` | How long to wait for Phoenix at startup |
| `TEMPORAL_ADDRESS` | `localhost:7233` | Where the Temporal server is |

## Project layout

```
src/support_agent/
  config.py, llm.py     settings and the OpenRouter model client
  domains.py            loads tau2 domains; lists which tools are irreversible
  graph/                the agent loop and the approval step
  guardrails/           call checks, conversation facts, trace masking
  mcp_server/           serves a domain's tools over MCP, and the client for it
  api/                  FastAPI app, saved conversations, and the two pages (api/static)
  bench/                runs the agent on tau2-bench
  evals/                metrics, reports and red-team attacks
  temporal/             optional durable workflow and worker
  tracing.py            sends traces to Phoenix
scripts/                downloads the benchmark data; makes customer logins
tests/
docs/                   HITL.md, EVALS.md, DEBUGGING.md, DEPLOY.md
deploy/                 Cloud Run script
video/                  source for the project video
```

To run one domain's tools as a standalone MCP server:

```bash
uv run python -m support_agent.mcp_server.server --domain retail --transport http
```

It serves `http://127.0.0.1:8100/mcp/` and has no authentication, so keep it on a private host.

## Tests

```bash
uv run pytest
```

The tests make no model calls: a scripted model stands in for the real one. The rest is real, including MCP server processes, the SQLite file and tau2's scoring. They cover approval, denial, edits, restarts, simultaneous reviewers, crashes partway through an action, every guardrail, and the red-team set-up itself.

The Temporal workflow tests run on a real Temporal dev server. It downloads on first use, about 120 MB, which can take several minutes:

```bash
uv run pytest -m temporal_server
```

## Deployment

There is a [Dockerfile](Dockerfile), a [Compose file](docker-compose.yml), a [Cloud Run script](deploy/cloudrun.sh) and an optional Temporal worker.

The Cloud Run script has been run on a new Google Cloud project. It builds the image with Cloud Build, stores the four secrets in Secret Manager, deploys, and only then makes the service public: anyone can open the pages, but chatting needs a customer login and reviewing needs the reviewer key. One always-on instance costs roughly $15–30 a month before model calls, which the $300 Google Cloud trial credit covers.

```bash
PROJECT_ID=my-project REGION=us-central1 deploy/cloudrun.sh
```

The Compose file has not been run. [docs/DEPLOY.md](docs/DEPLOY.md) says what was tested, how to change logins, and what to fix before real use.

## Known limits

- This is a demonstration on sample data, not a production service.
- Logins are off unless `CUSTOMER_ACCOUNTS` is set. Without them, anyone who can reach `/chat` can spend your model credit.
- Logins are a fixed list in one setting: there is no sign-up or password reset, and changing the list needs a restart.
- Conversations are saved in SQLite inside the container, so on Cloud Run they are lost when a new revision starts.
- Reviewers share one key, so the recorded name does not prove who decided.
- Nothing notifies reviewers that an action is waiting.
- Guardrails stop changes to another customer's records, but not lookups of them. Only the policy prompt covers that.
- No guardrail checks that the customer agreed to an action. That is up to the policy prompt and the reviewer.
- The sample customer database is in memory and resets when the API restarts. Saved conversations do not.
