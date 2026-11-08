# Sentinel Trading Systems — core engine (TASK 1)

A local-first, **paper-trading-only** crypto research and execution engine.

It ingests live public spot market data (Coinbase Exchange, no API keys),
validates it hard, computes deterministic technical indicators, asks a
configurable strategy for a signal, runs that signal through a **risk gate that
enforces hard limits in code**, simulates the fill with fees and slippage,
and persists every signal, decision, order, fill, position and equity point for
audit.

> **PAPER TRADING ONLY.** There is no live order placement, no wallet, no private
> key, no seed phrase, no withdrawal and no leverage anywhere in this repository —
> not even as stubs. `trading_mode` is validated in code
> (`sentinel/safety.py`) and the only accepted value is `paper`; anything else
> aborts the process. The LLM hook is interface-only and is structurally
> incapable of authorising or sizing a trade.

---

## 1. Status at a glance

| Component | Written | Executed & tested here |
|---|---|---|
| Coinbase public adapter (candles + ticker, pagination) | yes | **yes**, live API |
| Data validation (stale / gapped / incomplete / insane / ordering) | yes | **yes**, unit-tested, one test per reason code |
| Indicators (EMA, SMA, RSI, ATR, VWAP, realized vol, causal) | yes | **yes**, hand-computed values + no-lookahead proof |
| Strategy interface + `trend_momentum` reference strategy | yes | **yes** (YAML-parameterised) |
| Risk gate — 12 rejection rules, all before any order exists | yes | **yes**, one test per reason + duplicate guard |
| Paper engine: fills, fees, slippage, stops, ledger, equity curve | yes | **yes**, end-to-end on live data |
| Persistence (SQLAlchemy 2.0, portable, SQLite + Postgres) | yes | **yes**, SQLite here |
| Backtester with 70/30 time-based out-of-sample split | yes | **yes**, on 300 live hourly bars |
| Structured JSON logs with run ids | yes | **yes** |
| CLI (`init-db`, `fetch`, `backtest`, `paper`, `status`, `kill-switch`) | yes | **yes**, all six |
| LLM explain hook | interface + no-op only | **yes** (returns `None`), isolation test |
| FastAPI dashboard, Docker Compose, real Ollama adapter, Telegram, n8n hook | **not started** | — (TASK 2) |

Full evidence, raw command output and the honest list of gaps:
see `TASK1_REPORT.md` (shared workspace) — this README describes how to run it.

---

## 2. Prerequisites

* Python **3.11+** (built and tested on 3.12.3)
* Dependencies: `numpy pandas pyyaml sqlalchemy>=2.0 requests` (+ `pytest` to test)
* Outbound HTTPS to `https://api.exchange.coinbase.com` (public, unauthenticated)
* No API keys, no GPU, no Docker required for TASK 1
* ~150 MB of disk for the venv; the SQLite database grows by ~1 KB per candle

Binance is **not** implemented in this build: its API returns HTTP 451
(geo-blocked) from the build environment. `sentinel/data/binance.py` documents
that and raises a clear error rather than shipping untested network code. The
adapter interface stays pluggable.

---

## 3. Setup (this environment)

```bash
mkdir -p /srv/sentinel-trading && cd /srv/sentinel-trading
python3 -m venv .venv
.venv/bin/pip install numpy pandas pyyaml sqlalchemy requests pytest
```

Notes specific to this box:

* Build **under `/srv/sentinel-trading`** — `/home` has very little free space.
* No Docker daemon and no Ollama here; TASK 1 never needs them.

## 4. Commands (all executed here, all paper-only)

```bash
cd /srv/sentinel-trading
V=.venv/bin/python

# test suite (117 tests, includes one test that hits the live public API)
$V -m pytest -q
$V -m pytest -q -m live          # only the live end-to-end test

# create the schema (additive; never drops anything) and seed the kill switch
$V -m sentinel.cli init-db

# pull real Coinbase candles, validate, store
$V -m sentinel.cli fetch --symbol BTC-USD --granularity 3600 --limit 300

# backtest over stored candles with the real risk gate and fill model
$V -m sentinel.cli backtest --symbol BTC-USD --limit 300

# live-ish paper loop over real market data (2 passes over both symbols)
$V -m sentinel.cli paper --cycles 2

# catch-up replay: re-evaluate the newest 150 real bars and execute the most
# recent entry the gate approves (fills stay priced at that bar's close)
$V -m sentinel.cli paper --replay 150 --symbol BTC-USD

# inspect state (JSON: counts, latest equity, positions, rejections, limits)
$V -m sentinel.cli status

# global kill switch
$V -m sentinel.cli kill-switch on  --note "manual stop"
$V -m sentinel.cli kill-switch off
```

Every command exits non-zero on hard failure (e.g. `paper` returns 1 when every
cycle had to be skipped for lack of usable data, `fetch` returns 1 if a symbol
was rejected).

## 5. Repository layout

```
config/            settings.yaml  risk.yaml  strategy.yaml   (every number, no magic constants)
sentinel/
  safety.py        paper-mode guard: the only permitted trading_mode is "paper"
  config.py        YAML/env loading with validation
  errors.py        typed errors (ValidationError carries a reason code)
  logging_setup.py JSON-lines logger, run id on every record
  data/            base.py (OHLCV adapter interface)  coinbase.py  binance.py (disabled)  validation.py
  indicators/      sma ema rsi atr vwap realized_volatility — causal, hand-tested
  strategy/        base.py (Strategy/Signal)  trend_momentum.py
  risk/            RiskGate + RiskConfig + reason codes  ← the most important module
  engine/          fills.py (fees/slippage)  portfolio.py (P&L ledger)  paper.py (loop)  backtest.py
  db/              models.py (SQLAlchemy 2.0)  session.py  repo.py
  llm/             explain.py — interface + no-op only
  cli.py           init-db | fetch | backtest | paper | status | kill-switch
tests/             117 tests, incl. a live end-to-end run
```

## 6. Configuration

* `config/settings.yaml` — symbols (`BTC-USD`, `ETH-USD`), granularity,
  max data age, gap tolerance, DB URL, initial equity, log file.
* `config/risk.yaml` — every limit the gate enforces **and** the fee/slippage model.
* `config/strategy.yaml` — EMA/RSI/ATR/VWAP parameters and `min_confidence`.

Risk limits (defaults shipped):

| Limit | Default | Rejection reason |
|---|---|---|
| Per-trade notional | 10 % of equity | `POSITION_SIZE_CAP_EXCEEDED` |
| Risk per trade (entry→stop) | 1 % of equity | `POSITION_SIZE_CAP_EXCEEDED` |
| Gross exposure | 50 % of equity | `MAX_EXPOSURE_EXCEEDED` |
| Concurrent positions | 3 | `MAX_OPEN_POSITIONS_EXCEEDED` |
| Per-symbol concentration | 20 % of equity | `SYMBOL_CONCENTRATION_EXCEEDED` |
| Daily loss | 5 % from the day's opening equity | `DAILY_LOSS_LIMIT_HIT` |
| Max drawdown | 20 % from peak | `MAX_DRAWDOWN_EXCEEDED` |
| Data age | 7200 s | `STALE_DATA` |
| Suspicious bar (>35 % move) | — | `SUSPICIOUS_DATA` |
| Duplicate symbol+side | 300 s cooldown | `DUPLICATE_ORDER` |
| Kill switch | — | `KILL_SWITCH_ENGAGED` |
| Order geometry (qty/price/stop side) | — | `INVALID_ORDER` |
| Cash | available cash | `INSUFFICIENT_EQUITY` |

Exit (reduce-only) orders bypass the portfolio-health and sizing rules — so a
drawdown breach or the kill switch can never trap a position — but never the
freshness, sanity or duplicate rules. Set `kill_switch_blocks_exits: true` to
make the kill switch absolute.

## 7. Database

* Default here: **SQLite** at `sqlite:////srv/sentinel-trading/sentinel.db`.
* Owner's machine: set `DATABASE_URL` (see `.env.example`) to PostgreSQL.
  Models use generic `JSON` and plain `DateTime` (naive UTC) columns, so the same
  schema is created on both. `init-db` only ever *creates*: no drops, no alters.
* Tables: `runs`, `candles`, `signals`, `decisions`, `orders`, `fills`,
  `positions`, `equity_snapshots`, `backtest_results`, `system_state` (kill switch).

## 8. Tests

```bash
.venv/bin/python -m pytest -q            # 117 passed
```

Coverage highlights: hand-computed indicator values and a no-lookahead proof;
one test per data-validation reason code; **one test per risk rejection reason**;
duplicate-order guard (gate *and* the DB unique constraint); fill/fee/slippage
arithmetic with exact expected numbers; portfolio P&L; oversized-loss and oversell
protection; adapter-outage retry-then-skip; backtest determinism and OOS split;
structural tests proving no module submits authenticated requests and that the
decision path cannot import the LLM.

---

## 9. To run on the owner's RTX 5090 workstation

Target described by the owner: *Ubuntu/WSL2 + Docker Desktop + Ollama with
`nemotron-trench` / `nemotron-3.5-lightning`, existing Postgres and n8n.*

**What will work as-is**

* The engine, CLI, SQLite or Postgres storage and the whole test suite.
* `paper --cycles N` as a long-running paper loop against live Coinbase data
  (raise `settings.cycle_seconds` for a slower cadence).
* `backtest` with the 70/30 time split, and the kill switch stored in the database.
* `pyproject.toml` is present, so `pip install -e .` works if a console script is wanted.

**What is still unwired (TASK 2, not in this deliverable)**

* The FastAPI read-only dashboard, `/health`, and the Dockerfile/Compose stack.
* The real Ollama/Nemotron explainer. `sentinel/llm/explain.py` defines the
  interface and ships a no-op that returns `None`; nothing calls a model yet, and
  the decision path cannot import it (there is a test that fails if it ever does).
* Telegram alerts and the n8n scheduling hook.
* Postgres has **not** been exercised here — there is no Postgres in this
  environment and no Docker daemon. The models are written for portability and
  the DDL is generated by `create_all`, but "works on the owner's Postgres" is
  **untested** until it is run there. Use a separate database.

**Non-negotiable integration rules (backups first)**

* Sentinel must **never** overwrite, reset or migrate the existing
  `~/ai-workforce` databases, volumes, `.env` files or credentials.
* Create a **new, dedicated** Postgres database (e.g. `sentinel`) and point
  `DATABASE_URL` at it. Do not reuse an n8n or ai-workforce database.
* Back up before any change: `pg_dump` the target database and copy any `.env`
  to a timestamped backup first.
* Compose, when it arrives, must mount new volumes only — never `down -v`, never
  touch existing named volumes.
* `init-db` is additive by design: `create_all` creates missing tables and
  leaves existing ones untouched.

**Not implemented, by design (not an oversight)**

* Live order placement, exchange credentials, wallets, private keys, seed
  phrases, withdrawals, leverage/futures (no stub at all in this build).
  Any of these would require a separate, owner-approved change and a new review.

---

# TASK 2 — running it on the owner's workstation (WSL2)

> **PAPER TRADING ONLY.** Nothing below places a real order. There is no wallet,
> no private key, no withdrawal and no leverage code in this repository, and the
> read-only dashboard has no route that can change trading state.

## A. What Task 2 added

| Component | Where | Verified here? |
|---|---|---|
| Read-only FastAPI dashboard (17 GET endpoints + 1 HTML page) | `sentinel/web/` | **yes** — started on 127.0.0.1:8010, real `curl` output in `TASK2_REPORT.md` |
| `sentinel tick` — one paper cycle, the n8n hook | `sentinel/cli.py` | **yes** — ran against live Coinbase data |
| Ollama/Nemotron explain-only adapter | `sentinel/llm/ollama.py` | **yes** — against a local HTTP stub; no real Ollama in the build env |
| Optional Telegram alerts (off by default) | `sentinel/alerts/telegram.py` | **yes** — mocked transport, both configured and unconfigured paths |
| Postgres path | `DATABASE_URL` | **yes** — PostgreSQL 16.15 on port 5433, schema created, suite green |
| Dockerfile, `.dockerignore`, `docker-compose.yml`, `.env.example` | repo root | **YAML parses; never built or run** (no Docker daemon here) |
| n8n scheduling | `docs/n8n-scheduling.md` | **not tested** — instructions only |

## B. One-time setup on the workstation

1. **WSL2 + Docker Desktop**, with the WSL2 integration enabled for this distro.
   Check inside WSL: `docker version && docker compose version`.
2. **Ollama on Windows** (or in WSL) with the two models:
   ```bash
   ollama pull nemotron-trench:latest
   ollama pull nemotron-3.5-lightning:latest
   ollama list
   ```
   Keep it on `127.0.0.1:11434`. The container reaches it through
   `host.docker.internal` (already configured in `docker-compose.yml`).
3. **Back up first** — see section D. Do not skip it.

## C. Launch

```bash
cd /path/to/sentinel-trading
cp .env.example .env          # then edit POSTGRES_PASSWORD (and only that, to start)
docker compose -p sentinel up -d --build
docker compose -p sentinel ps

# create the schema (additive; never drops a table) and pull real candles
docker compose -p sentinel exec app python -m sentinel.cli init-db
docker compose -p sentinel exec app python -m sentinel.cli fetch --symbol BTC-USD --limit 300

# one paper cycle — the command an n8n Schedule Trigger calls
docker compose -p sentinel exec app python -m sentinel.cli tick

# status + the global stop (the CLI is the only place these live)
docker compose -p sentinel exec app python -m sentinel.cli status
docker compose -p sentinel exec app python -m sentinel.cli kill-switch on
```

Open the dashboard at **http://127.0.0.1:8010** on the Windows side (it is
published on the loopback interface only). Everything there is read-only.

Tear down without touching other projects: `docker compose -p sentinel down`
(keeps the `sentinel_pgdata` volume). Add `-v` only if you want the sentinel
database gone.

### Pointing at the owner's existing Postgres instead of the bundled one

Use a **new database name** (`sentinel`) — never an existing n8n or
ai-workforce database:

```bash
# as the postgres superuser, once:
CREATE ROLE sentinel LOGIN PASSWORD '<a new secret>';
CREATE DATABASE sentinel OWNER sentinel;
```

then set in `.env`:

```
DATABASE_URL=postgresql+psycopg://sentinel:<secret>@host.docker.internal:5432/sentinel
```

and drop the bundled `db` service with a *separate* override file, so their
existing compose file is never edited:

```bash
docker compose -p sentinel -f docker-compose.yml -f docker-compose.no-db.yml up -d
```

(`docker-compose.no-db.yml` is a documented two-line override: remove the `db`
service and the `depends_on`.)

## D. Backups-first integration note for `~/ai-workforce`

Sentinel is a **separate compose project** (`sentinel`) with its own container
names, its own named volumes (`sentinel_pgdata`, `sentinel_logs`), its own
network and its own host ports (8010, 5433). It never references, reuses, resets
or `external:`-links anything in the owner's stack.

Before touching anything on the workstation:

```bash
cd ~/ai-workforce
cp docker-compose.yml docker-compose.yml.bak-$(date +%Y%m%d)
cp .env .env.bak-$(date +%Y%m%d) 2>/dev/null || true
docker compose exec -T <their-db-service> pg_dump -U <their-user> <their-db> \
  > ~/ai-workforce-backup-$(date +%Y%m%d).sql
```

Rules:
* **Never edit their `docker-compose.yml` in place.** Sentinel runs from its own
  directory with `-p sentinel`; if a change to their file is unavoidable, write a
  *new* override file (`docker-compose.sentinel.yml`) and pass it with `-f`.
* Never `docker compose down -v`, never `docker volume rm`, never
  `docker system prune` while their stack is running.
* Do not `git checkout`/`git reset` inside `~/ai-workforce`: it is not ours.
* Sentinel only ever *adds* a database it owns; it does not migrate, alter or
  write to any other database.

## E. Still "written but NOT tested here"

PostgreSQL (verified here on a real server, but not on *their* instance), the
Docker image and Compose stack (no daemon in this environment), real
Ollama/Nemotron calls (no model here — only a stub), Telegram delivery (only a
mocked transport), the n8n workflow itself, and multi-day loop stability.
