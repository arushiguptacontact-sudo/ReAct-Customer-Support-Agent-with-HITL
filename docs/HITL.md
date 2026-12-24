# Where the human sits

A person decides at one point: after the agent has chosen an irreversible action and the guardrails have passed it, and before it runs.

```mermaid
sequenceDiagram
  participant C as Customer
  participant A as Agent
  participant R as Reviewer
  participant T as Tools
  C->>A: cancel my order
  A->>T: look up customer and order
  A->>C: details, do you confirm?
  C->>A: yes
  Note over A: wants cancel_pending_order, guardrails pass
  A-->>R: paused, waiting for review
  R->>A: approve, deny or edit
  A->>T: cancel (only if approved)
  A->>C: the result
```

## What needs review

An action is irreversible if it moves money, or if the agent could not undo it with its own tools. The list is `WRITE_EFFECTS` in `src/support_agent/domains.py`: 13 of the 43 tools. Lookups and reversible changes, such as an address, go ahead without review, so reviewers see only decisions that matter. Adding a data-changing tool without classifying it is an error at startup.

## What the reviewer can do

| Decision | Effect |
|---|---|
| `approve` | The action runs exactly as shown. |
| `deny` | Nothing runs. The agent is given the reason and tells the customer. |
| `edit` | The action runs with the reviewer's arguments, after they pass the same guardrails. An edit that fails is refused and the action keeps waiting. |

Each decision names the action it is for, so it cannot be applied to a different one, and an action can be decided only once. Decisions are recorded with the reviewer's name and reason.

The customer sees only that a review is pending. Review endpoints need a separate key and are off until `REVIEWER_API_KEY` is set.

## Try it

Set `REVIEWER_API_KEY` in `.env`, then start the API:

```bash
uv run uvicorn support_agent.api.app:app
```

Interactive docs are at http://127.0.0.1:8000/docs.

| Who | Endpoint |
|---|---|
| Customer | `POST /chat` with `domain` to start or `thread_id` to continue; `GET /threads/{id}` |
| Reviewer | `GET /approvals`; `POST /threads/{id}/approve` with `request_id`, `decision`, `reviewer` |

## Known limits

- Reviewers share one key, so the recorded name is not proof of who decided.
- `/chat` needs a login only when `CUSTOMER_ACCOUNTS` is set, as it is on the live demo. Without it, anyone who can reach `/chat` can spend model credit, so keep it on a private network.
- Pending reviews survive a restart, but the tau2 customer database is in memory and resets.
- Run one API process per database file.
- Nothing notifies reviewers. Requests do not expire, except in the [Temporal version](DEPLOY.md#temporal-optional).
