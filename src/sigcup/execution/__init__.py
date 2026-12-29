"""Executor: the only package (with ops/kill_switch.py) allowed to call SIG write
endpoints. Bots never import this; they get a RiskGatedExecutor."""
