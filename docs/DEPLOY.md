# Deployment

| Piece | Status |
|---|---|
| API on your machine (`uvicorn`) | Run and tested |
| `Dockerfile` | Linted. Its install steps and start command were followed by hand on macOS; the image has not been built |
| `docker-compose.yml` | Checked against the Compose schema; not run |
| `deploy/cloudrun.sh` | Passes ShellCheck; not run |
| Temporal model and tool steps | Tested without a server |
| Temporal workflow | Loads in Temporal's sandbox; **not yet run on a Temporal server** |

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

It stores both keys in Secret Manager, runs as its own service account, and keeps the service private, because `/chat` has no login of its own.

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
