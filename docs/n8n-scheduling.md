# Scheduling Sentinel paper cycles with n8n

**Status: instructions only — this was NOT tested here** (there is no n8n and no
Docker daemon in the build environment). Nothing in this document enables live
trading; it only says how to make n8n call a command that runs *one paper cycle*.

## The safe option: Schedule Trigger → Execute Command

n8n must run on the same machine (or reach a host) where the Sentinel container
runs. In n8n: **Workflow → Add Trigger → Schedule Trigger** (e.g. every 15
minutes), then add an **Execute Command** node:

```
docker exec sentinel-app python -m sentinel.cli tick
```

`tick` runs **exactly one** paper cycle over the configured symbols, writes the
usual signals/decisions/fills/equity rows, sends the optional alerts, prints one
JSON object and exits 0 (or 1 if every symbol was skipped/failed — use that as a
failure signal in n8n).

Point n8n at the dashboard for read-only follow-up checks (HTTP Request node,
GET only): `http://127.0.0.1:8010/health`, `/api/decisions?limit=20`,
`/api/risk`. There is no endpoint that can place, modify or cancel anything, and
the kill switch can only be moved from the CLI.

## Tokens and the network

* There is **no HTTP trigger that runs a cycle** in this build, on purpose: an
  unauthorised HTTP call must not be able to write rows. If one is added later it
  must require a token from the environment (never a query parameter) and must be
  structurally incapable of live execution.
* If n8n runs in a *different* container or host, `docker exec` needs the Docker
  socket or an explicit remote endpoint. Exposing the Docker socket to n8n hands
  it root-equivalent access to the whole machine — prefer scheduling on the host
  (cron/WSL) if n8n is elsewhere.
* Keep the JSON log (`logs/sentinel.jsonl`) and the database as the audit trail;
  n8n's execution log is not a substitute.

## What to check afterwards

```bash
docker logs --tail 50 sentinel-app
docker exec sentinel-app python -m sentinel.cli status
curl -s http://127.0.0.1:8010/health
```
