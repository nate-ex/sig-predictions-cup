-- sigcup schema v3: thinness table snapshots (ops/thinness.py). Idempotent.
-- Applied statement by statement at startup by sigcup.ops.thinness.ThinnessTracker (same
-- mechanism as 002_flow_intel.sql: no DO blocks here, keep it splittable on ';').
-- One row per exchange per snapshot (every 5 minutes). Read-only analytics: nothing in
-- the order path reads this table.

CREATE TABLE IF NOT EXISTS thinness_snapshots (
    ts                 timestamptz      NOT NULL,
    exchange_id        text             NOT NULL,
    market_id          text             NOT NULL,
    fair               double precision NOT NULL,   -- YES-normalized fair value
    confidence         double precision,
    fair_age_s         double precision,
    fair_fresh         boolean          NOT NULL,
    verified           boolean          NOT NULL,   -- mapping verified
    mid                double precision,            -- SIG book mid (YES)
    mid_gap            double precision,            -- mid - fair
    buy_move_10k       double precision,            -- price move away from fair, $10k buy
    sell_move_10k      double precision,            -- same, $10k sell
    buy_catch_ppd_10k  double precision,            -- catcher profit per $ of our cash
    sell_catch_ppd_10k double precision,
    metrics            jsonb            NOT NULL,   -- the full row served by GET /thinness
    PRIMARY KEY (ts, exchange_id)
);
CREATE INDEX IF NOT EXISTS thinness_snapshots_ex_ts ON thinness_snapshots (exchange_id, ts DESC);
