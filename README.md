# SIG Predictions Cup Trading System

I finished 22nd of 1,969 in the Susquehanna International Group Predictions Cup with this automated trading system. I ran it through all of October 2026 and turned $100K of virtual capital into $271,749 (+171.7%, Sharpe 4.19).

## The idea

The tournament was a prediction market on the 2026 midterms. Early on I noticed the order books were thin, and impatient players often sent large market orders that pushed prices 10 to 30 points away from where Kalshi and Polymarket valued the races. So I built a system to be on the other side of those trades. It rested deep limit orders where the sweeps would run out, then sold the inventory back toward fair value.

## What I learned

This was my first real shot at market making, and I learned a ton.

- **Depth is a tradeoff.** Quote too close and noise fills you. Too deep and the sweeps never reach you. Replaying 1.3M real trades helped me find the sweet spot, about 3 points past the mid.
- **Queue position matters more than I expected.** Resting just 1 or 2 ticks in front of the crowd is what actually got me filled.
- **A good algo without speed doesn't get paid.** I ended up renting an AWS server closer to the tournament's servers to cut my order round trip time.
- **Inventory competes for capital.** Selling back fast meant less edge per trade, but it freed up cash for the next opportunity.
- **Edges decay.** The profit from overpaying takers fell about 10x after the first week as other players caught on, which forced me to keep adapting.

## How it works

Event driven Python with a single risk gate in front of every order.

```
Kalshi + Polymarket feeds -> fair value engine -> bots propose orders
                                                        |
                                                        v
                          SIG API <- executor <- risk manager (every order)
```

- Every order goes through the risk manager in `src/sigcup/risk/`. The bots can't call the order endpoints directly.
- A kill switch cancels all orders, halts every bot, and blocks new orders until I turn trading back on.
- Each order gets an idempotency key that is saved before it is sent, so a retry can never place the same order twice.
- One rate limiter keeps the whole account under SIG's limit of 100 reads and 30 writes per minute.
- LLM agents can analyze and suggest, but they never place orders.

## Repo map

| Path | What's there |
|---|---|
| `src/sigcup/risk/` | The risk manager every order passes through |
| `src/sigcup/execution/` | The executor that sends approved orders |
| `src/sigcup/fairvalue/` | Fair value built from Kalshi and Polymarket prices |
| `src/sigcup/bots/` | The trading bots (catcher, recycler, sweep buckets, market maker) |
| `src/sigcup/clients/` | Clients for the SIG, Kalshi and Polymarket APIs |
| `src/sigcup/mock/` | A mock exchange for offline testing |
| `infra/ladder_sync.py` | The deep order ladder I ran in October |
| `research/` | Historical analysis and the sweep capture scripts |
| `tests/` | 2,562 tests |

## Running the tests

```
uv sync
uv run pytest
```

The tests run offline against the mock exchange.

## Data

No trade data from the competition is included. SIG owns the data generated on its platform, so the research scripts are here without their inputs. The repo does include the list of markets from before trading opened, my mapping of each SIG market to its Kalshi and Polymarket equivalent, and the public Kalshi, Polymarket and election data the tests need.

## How I built it

I designed the strategy and made every risk call, and I built the system with Claude Code as my engineering partner.
