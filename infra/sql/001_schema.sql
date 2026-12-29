-- sigcup schema v1 (Postgres 16 + TimescaleDB). Idempotent: safe to run repeatedly.
-- Applied automatically by docker-entrypoint-initdb.d on a fresh volume, and by
-- sigcup.data.storage.Storage.apply_schema() at startup.
-- If TimescaleDB is unavailable (e.g. plain Postgres / RDS), tables are still created as
-- ordinary tables; hypertable conversion is skipped with a NOTICE.

DO $$
BEGIN
    CREATE EXTENSION IF NOT EXISTS timescaledb;
EXCEPTION WHEN OTHERS THEN
    RAISE NOTICE 'timescaledb not available (%); using plain tables', SQLERRM;
END
$$;

-- Helper: convert to a hypertable when TimescaleDB is present.
CREATE OR REPLACE FUNCTION sigcup_hypertable(tbl regclass, col text, chunk interval)
RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
        PERFORM create_hypertable(tbl, col, chunk_time_interval => chunk,
                                  if_not_exists => TRUE, migrate_data => TRUE);
    END IF;
END
$$;

-- ---------------------------------------------------------------------------------------
-- Audit / generic logs
-- ---------------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS api_calls (
    ts              timestamptz      NOT NULL,
    key_name        text,
    service         text             NOT NULL DEFAULT 'sig',   -- sig | kalshi | polymarket
    method          text             NOT NULL,
    path            text             NOT NULL,
    params          jsonb,
    request         jsonb,                                       -- redacted
    response        jsonb,                                       -- redacted
    status          integer,
    error_code      text,
    latency_ms      double precision,
    idempotency_key uuid,
    attempt         integer
);
SELECT sigcup_hypertable('api_calls', 'ts', interval '1 day');
CREATE INDEX IF NOT EXISTS api_calls_key_ts ON api_calls (key_name, ts DESC);
CREATE INDEX IF NOT EXISTS api_calls_status_ts ON api_calls (status, ts DESC);
CREATE INDEX IF NOT EXISTS api_calls_idem ON api_calls (idempotency_key) WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS events (
    ts      timestamptz NOT NULL,
    kind    text        NOT NULL,
    payload jsonb       NOT NULL
);
SELECT sigcup_hypertable('events', 'ts', interval '1 day');
CREATE INDEX IF NOT EXISTS events_kind_ts ON events (kind, ts DESC);

-- ---------------------------------------------------------------------------------------
-- Order path (written synchronously BEFORE sending)
-- ---------------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS order_intents (
    intent_id     uuid PRIMARY KEY,
    created_at    timestamptz      NOT NULL,
    bot           text             NOT NULL,
    strategy      text             NOT NULL,
    speed         text             NOT NULL,
    exchange_id   text             NOT NULL,
    market_id     text             NOT NULL,
    side          text             NOT NULL,
    action        text             NOT NULL,
    quantity      integer          NOT NULL,
    price         double precision NOT NULL,
    expiration    timestamptz,
    fair_value    double precision,
    min_edge      double precision,
    reason        text,
    risk_reducing boolean          NOT NULL DEFAULT FALSE,
    exception_tag text,
    payload       jsonb            NOT NULL
);
CREATE INDEX IF NOT EXISTS order_intents_strategy_ts ON order_intents (strategy, created_at DESC);
CREATE INDEX IF NOT EXISTS order_intents_exchange_ts ON order_intents (exchange_id, created_at DESC);

CREATE TABLE IF NOT EXISTS risk_decisions (
    id              bigserial PRIMARY KEY,
    intent_id       uuid        NOT NULL,
    decided_at      timestamptz NOT NULL,
    approved        boolean     NOT NULL,
    reasons         text[]      NOT NULL DEFAULT '{}',
    detail          text,
    idempotency_key uuid,
    exposure        jsonb,
    mode            text        NOT NULL
);
CREATE INDEX IF NOT EXISTS risk_decisions_intent ON risk_decisions (intent_id);
CREATE INDEX IF NOT EXISTS risk_decisions_ts ON risk_decisions (decided_at DESC);
CREATE INDEX IF NOT EXISTS risk_decisions_rejected ON risk_decisions (decided_at DESC) WHERE NOT approved;

-- One row per idempotency key; mirrors sigcup.core.models.OrderRecord (upserted).
CREATE TABLE IF NOT EXISTS orders (
    idempotency_key      uuid PRIMARY KEY,
    intent_id            uuid             NOT NULL,
    key_name             text             NOT NULL,
    exchange_id          text             NOT NULL,
    status               text             NOT NULL,
    order_id             text,
    side                 text,
    action               text,
    price                double precision,
    quantity             integer,
    remaining_quantity   double precision,
    quantity_traded      double precision NOT NULL DEFAULT 0,
    total_cost           double precision NOT NULL DEFAULT 0,
    fill_price           double precision,
    terminal_reason_code text,
    all_economics        jsonb,
    http_status          integer,
    error_code           text,
    error_message        text,
    attempts             integer          NOT NULL DEFAULT 0,
    sent_at              timestamptz,
    updated_at           timestamptz      NOT NULL,
    created_at           timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS orders_order_id ON orders (order_id) WHERE order_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS orders_status ON orders (status, updated_at DESC);
CREATE INDEX IF NOT EXISTS orders_exchange ON orders (exchange_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS orders_intent ON orders (intent_id);

CREATE TABLE IF NOT EXISTS fills (
    dedupe_key  text PRIMARY KEY,
    fill_id     text,
    order_id    text,
    exchange_id text             NOT NULL,
    market_id   text             NOT NULL,
    side        text             NOT NULL,
    price       double precision NOT NULL,   -- YES-normalized
    quantity    double precision NOT NULL,
    executed_at timestamptz      NOT NULL,
    origin      text             NOT NULL,
    recorded_at timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS fills_order ON fills (order_id);
CREATE INDEX IF NOT EXISTS fills_exchange_ts ON fills (exchange_id, executed_at DESC);
CREATE INDEX IF NOT EXISTS fills_ts ON fills (executed_at DESC);

CREATE TABLE IF NOT EXISTS positions_snapshots (
    ts             timestamptz      NOT NULL,
    source         text             NOT NULL,      -- rest | local | reconcile
    exchange_id    text             NOT NULL,
    market_id      text             NOT NULL,
    quantity       double precision NOT NULL,      -- + YES / - NO
    avg_cost       double precision,
    cost_basis     double precision,
    current_price  double precision,
    unrealized_pnl double precision
);
SELECT sigcup_hypertable('positions_snapshots', 'ts', interval '7 days');
CREATE INDEX IF NOT EXISTS positions_snapshots_ex_ts ON positions_snapshots (exchange_id, ts DESC);

-- ---------------------------------------------------------------------------------------
-- Market data (hypertables)
-- ---------------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS book_snapshots (
    ts             timestamptz      NOT NULL,      -- received_at
    exchange_id    text             NOT NULL,
    market_id      text             NOT NULL,
    as_of_sequence bigint,
    as_of_at       timestamptz,
    bids           jsonb            NOT NULL,      -- top 5 [[price, qty], ...] YES terms
    asks           jsonb            NOT NULL,
    best_bid       double precision,
    best_ask       double precision,
    mid            double precision,
    spread         double precision,
    bid_depth5     double precision,
    ask_depth5     double precision,
    next_expiry_at timestamptz,
    origin         text             NOT NULL
);
SELECT sigcup_hypertable('book_snapshots', 'ts', interval '1 day');
CREATE INDEX IF NOT EXISTS book_snapshots_ex_ts ON book_snapshots (exchange_id, ts DESC);

CREATE TABLE IF NOT EXISTS trades (
    ts          timestamptz      NOT NULL,         -- executed_at
    trade_id    text,
    sequence    bigint,
    exchange_id text             NOT NULL,
    market_id   text             NOT NULL,
    price       double precision NOT NULL,         -- YES-normalized
    quantity    double precision NOT NULL,
    recorded_at timestamptz      NOT NULL DEFAULT now()
);
SELECT sigcup_hypertable('trades', 'ts', interval '7 days');
CREATE UNIQUE INDEX IF NOT EXISTS trades_dedupe ON trades (exchange_id, trade_id, ts);
CREATE INDEX IF NOT EXISTS trades_ex_ts ON trades (exchange_id, ts DESC);

CREATE TABLE IF NOT EXISTS external_quotes (
    ts            timestamptz      NOT NULL,
    source        text             NOT NULL,       -- kalshi | polymarket
    external_id   text             NOT NULL,
    bid           double precision,
    ask           double precision,
    last          double precision,
    volume_24h    double precision,
    last_trade_ts timestamptz
);
SELECT sigcup_hypertable('external_quotes', 'ts', interval '1 day');
CREATE INDEX IF NOT EXISTS external_quotes_id_ts ON external_quotes (source, external_id, ts DESC);

CREATE TABLE IF NOT EXISTS fair_values (
    ts                  timestamptz      NOT NULL,
    exchange_id         text             NOT NULL,
    p                   double precision NOT NULL,
    confidence          double precision NOT NULL,
    input_ts            timestamptz      NOT NULL,
    source_disagreement double precision,
    sources             jsonb            NOT NULL
);
SELECT sigcup_hypertable('fair_values', 'ts', interval '1 day');
CREATE INDEX IF NOT EXISTS fair_values_ex_ts ON fair_values (exchange_id, ts DESC);

CREATE TABLE IF NOT EXISTS leaderboard_snapshots (
    ts           timestamptz      NOT NULL,
    period       text             NOT NULL DEFAULT 'all',
    rank         integer          NOT NULL,
    profile_id   text             NOT NULL,
    username     text,
    pnl          double precision,
    trades_count integer,
    volume       double precision,
    win_rate     double precision,
    roi          double precision
);
SELECT sigcup_hypertable('leaderboard_snapshots', 'ts', interval '7 days');
CREATE INDEX IF NOT EXISTS leaderboard_profile_ts ON leaderboard_snapshots (profile_id, ts DESC);
CREATE INDEX IF NOT EXISTS leaderboard_ts_rank ON leaderboard_snapshots (ts DESC, rank);

-- ---------------------------------------------------------------------------------------
-- Ops
-- ---------------------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS kill_switch_log (
    id     bigserial PRIMARY KEY,
    ts     timestamptz NOT NULL,
    active boolean     NOT NULL,
    reason text        NOT NULL,
    actor  text        NOT NULL,
    detail jsonb
);
CREATE INDEX IF NOT EXISTS kill_switch_log_ts ON kill_switch_log (ts DESC);

CREATE TABLE IF NOT EXISTS reconciliation_runs (
    id               bigserial PRIMARY KEY,
    ts               timestamptz NOT NULL,
    trigger          text        NOT NULL,     -- scheduled | ws_gap | startup | manual
    ok               boolean     NOT NULL,
    positions_checked integer,
    orders_checked   integer,
    max_drift_frac   double precision,
    drift            jsonb,
    detail           text
);
CREATE INDEX IF NOT EXISTS reconciliation_runs_ts ON reconciliation_runs (ts DESC);

CREATE TABLE IF NOT EXISTS probe_results (
    id       bigserial PRIMARY KEY,
    ts       timestamptz NOT NULL,
    probe_id text        NOT NULL,             -- P1..P8
    ok       boolean     NOT NULL,
    summary  text        NOT NULL,
    detail   jsonb
);
CREATE INDEX IF NOT EXISTS probe_results_probe ON probe_results (probe_id, ts DESC);

CREATE TABLE IF NOT EXISTS sniper_candidates (
    id          bigserial PRIMARY KEY,
    ts          timestamptz      NOT NULL,
    run_id      text             NOT NULL,     -- e.g. "scan-1155", "rescan-1200:30"
    exchange_id text             NOT NULL,
    market_id   text,
    side        text             NOT NULL,
    action      text             NOT NULL DEFAULT 'buy',
    price       double precision,              -- side-relative
    fair_value  double precision,              -- YES terms
    edge        double precision,
    size        integer,
    confidence  double precision,
    selected    boolean          NOT NULL DEFAULT FALSE,
    reason      text,
    detail      jsonb
);
CREATE INDEX IF NOT EXISTS sniper_candidates_run ON sniper_candidates (run_id, edge DESC);
CREATE INDEX IF NOT EXISTS sniper_candidates_ex ON sniper_candidates (exchange_id, ts DESC);

-- ---------------------------------------------------------------------------------------
-- Retention (Nate 10-15): keep 3 days of the high-volume time series. Unbounded, they
-- filled the 77 GB disk on 10-11 (fair_values 35 GB, book_snapshots 15 GB,
-- external_quotes 11 GB) and stopped the app for ~4 days. TimescaleDB drops whole day
-- chunks, so space comes back at once.
-- ---------------------------------------------------------------------------------------

DO $$
DECLARE
    tbl text;
BEGIN
    IF EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'timescaledb') THEN
        FOREACH tbl IN ARRAY ARRAY['book_snapshots', 'fair_values', 'external_quotes'] LOOP
            PERFORM add_retention_policy(tbl::regclass, interval '3 days', if_not_exists => TRUE);
        END LOOP;
    END IF;
END
$$;
