"""Risk manager, exposure book, loss stops and the risk-gated gateway.

Bots receive ONLY a ``sigcup.risk.gateway.RiskGatedExecutor`` (``OrderGateway``).
Import submodules directly (no re-exports here, to keep import order cycle-free).
"""
