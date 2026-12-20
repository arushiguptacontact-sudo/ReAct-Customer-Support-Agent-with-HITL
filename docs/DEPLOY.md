# Deployment

| Piece | Status |
|---|---|
| API on your machine (`uvicorn`) | Run and tested |
| `Dockerfile` | Built by Cloud Build and run on Cloud Run |
| `docker-compose.yml` | Checked against the Compose schema; not run |
| `deploy/cloudrun.sh` | Run on a new project: deployed, and pages and `/chat` answered |
| Customer logins | Tested (`tests/test_logins.py`) and tried in a browser locally |
| Temporal workflow | Tested on a local Temporal dev server (`uv run pytest -m temporal_server`) |

## Docker Compose

Fill in `.env` first (see the README). The API is then on http://localhost:8000 and Phoenix on http://localhost:6006, published on this machine only.

```bash
docker compose up --build
```

## Cloud Run

Needs the `gcloud` CLI, signed in, and a project with billing. The script creates billable resources, including one instance that is always on.

```bash
PROJECT_ID=my-project REGION=us-central1 deploy/cloudrun.sh
```

Make the customer logins first, one entry per customer:

```bash
uv run python scripts/add_customer.py
```

The script asks for each secret it has not stored yet: paste your OpenRouter key, a reviewer key, and the login entries separated by commas. It makes `SESSION_SECRET` itself. All four go in Secret Manager, and the service runs as its own account that can read only them.

The service is public: anyone can open the pages, but chatting needs a customer login and reviewing needs the reviewer key. Images are built by a second account of its own, because new projects give Cloud Build's default account no roles; it may use only its two build buckets and the image repository, and write logs.

To add, remove or change a login, store the whole list again, then run the script again so a new revision reads it. That also clears conversations, as below.

```bash
printf '%s' 'alice:scrypt...,bob:scrypt...' | gcloud secrets versions add CUSTOMER_ACCOUNTS --project my-project --data-file=-
```

On Cloud Run, `/healthz` returns Google's own 404: paths ending in `z` are reserved and never reach the app. Check the service with `/` instead.

**Do not use it for real work as it stands.** Conversations and pending approvals are in a SQLite file inside the single instance, so they are lost when Cloud Run replaces it, including on every deploy. To fix that, move the checkpointer to Postgres or use Temporal below.

## Temporal (optional)

Each conversation becomes a workflow, so the state lives in Temporal instead of SQLite. It is a separate way to run conversations: the HTTP API does not go through it.

| | SQLite API | Temporal |
|---|---|---|
| Pending approval after a crash | kept, if the disk is | kept |
| Nobody reviews | waits forever | denied after 24 hours |
| Model call fails | customer tries again | retried until it works |
| Data-changing call fails midway | not repeated; agent told to check | the same |

Start a Temporal dev server and the worker, with Docker:

```bash
docker compose --profile temporal up --build
```

Or run only the worker, against a server at `TEMPORAL_ADDRESS` (default `localhost:7233`):

```bash
uv run --extra temporal python -m support_agent.temporal.worker
```

Clients start `ConversationWorkflow`, send customer messages with the `say` update, and answer reviews with the `review` update. `tests/test_temporal.py` shows each one. To run the workflow tests, which download a Temporal dev server (about 22 MB or more) on first use:

```bash
uv run pytest -m temporal_server
```

Temporal stores the whole conversation, including customer details, in its history. Encrypt it with a payload codec before using real data. Run one worker, because the sample customer database is in its memory.
