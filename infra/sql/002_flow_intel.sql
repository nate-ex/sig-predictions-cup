-- sigcup schema v2: flow intelligence (sweeps + competitor buckets). Idempotent.
-- Written by sigcup.ops.flow_intel.FlowIntelWriter, which also applies this file
-- statement by statement at startup (no DO blocks here: keep it splittable on ';').
-- Plain tables (not hypertables) so the text primary keys stay simple.

CREATE TABLE IF NOT EXISTS flow_sweeps (
    sweep_id      text PRIMARY KEY,
    started_at    timestamptz      NOT NULL,
    ended_at      timestamptz      NOT NULL,
    exchange_id   text             NOT NULL,
    market_id     text             NOT NULL,
    direction     text             NOT NULL,   -- buy (taker bought YES) | sell
    total_shares  double precision NOT NULL,
    price_lo      double precision NOT NULL,   -- YES-normalized
    price_hi      double precision NOT NULL,
    vwap          double precision NOT NULL,
    levels_hit    integer          NOT NULL,
    fair_value    double precision,
    gift          double precision NOT NULL,   -- sum |price - fair| x shares
    ours_shares   double precision NOT NULL DEFAULT 0,
    others_shares double precision NOT NULL DEFAULT 0,
    ours_gift     double precision NOT NULL DEFAULT 0,
    levels        jsonb            NOT NULL,   -- [{price, qty, ours, resting_before, ...}]
    flags         text[]           NOT NULL DEFAULT '{}',
    recorded_at   timestamptz      NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS flow_sweeps_ts ON flow_sweeps (started_at DESC);
CREATE INDEX IF NOT EXISTS flow_sweeps_ex_ts ON flow_sweeps (exchange_id, started_at DESC);

-- One row per bucket lifetime (upserted while live; gone_at set when it leaves the book).
CREATE TABLE IF NOT EXISTS flow_buckets (
    bucket_id   text PRIMARY KEY,               -- exchange:side:price:first_seen
    exchange_id text             NOT NULL,
    market_id   text             NOT NULL,
    side        text             NOT NULL,      -- bid | ask (YES-normalized book side)
    price       double precision NOT NULL,
    first_seen  timestamptz      NOT NULL,
    last_seen   timestamptz      NOT NULL,
    gone_at     timestamptz,
    size_first  double precision NOT NULL,
    size_last   double precision NOT NULL,
    size_peak   double precision NOT NULL,
    ours_last   double precision NOT NULL DEFAULT 0,
    ref_price   double precision,
    history     jsonb            NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS flow_buckets_ex_seen ON flow_buckets (exchange_id, first_seen DESC);
CREATE INDEX IF NOT EXISTS flow_buckets_live ON flow_buckets (exchange_id, side) WHERE gone_at IS NULL;
