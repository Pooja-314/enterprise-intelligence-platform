# Demonstration script

Record the running application, not slides. Target length: 5 minutes. Use only the synthetic demo data, and keep `.env` files, keys and other browser tabs off screen.

## Set up

```bash
alembic upgrade head
uvicorn app.main:app --port 8000
streamlit run frontend/app.py
```

## Scenes

| # | Show | Say |
|---:|---|---|
| 1 | `curl -i localhost:8000/api/v1/documents`, then again with `-H 'X-User-Id: 1'` | Both return 401. A header cannot claim an identity. |
| 2 | Register Alice, upload `leave_and_travel_policy.md` and `data_protection_standard.pdf` from the benchmark corpus | Documents belong to the person who uploads them. |
| 3 | Alice asks: “What encryption is required at rest for payment tokens, and when are payment tokens deleted?” | The answer needs two pages, and cites both. |
| 4 | Alice asks for the chief executive's salary | It declines, because no document says so. |
| 5 | Log in as Bob: empty document list; the same question finds nothing | Search and the agent use the same ownership filter. |
| 6 | Terminal: `ENVIRONMENT=production python -c "import app.config"` | Production refuses to start with default secrets. |
| 7 | The live evaluation report | Read out the real pass rate, including the failures. |

## Before you publish

- Every number you say must be on screen or in a committed report.
- Say which parts are simulated; the list is in the README.
- Upload to YouTube, then put the link in the README next to "Demonstration video".
