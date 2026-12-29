"""Mock SIG participant API for paper / mock-live end-to-end runs (never touches SIG).

    from sigcup.mock import MockConfig, MockState, create_app
    app = create_app(MockState(MockConfig(open_at=...)))

CLI: ``.venv/bin/python -m sigcup.mock.server --port 8099``
"""

from sigcup.mock.engine import Engine, EngineError
from sigcup.mock.faults import FaultInjector, FaultKind
from sigcup.mock.fixtures import Universe, generate_universe, load_snapshot
from sigcup.mock.server import ME, MockConfig, MockState, create_app

__all__ = [
    "ME",
    "Engine",
    "EngineError",
    "FaultInjector",
    "FaultKind",
    "MockConfig",
    "MockState",
    "Universe",
    "create_app",
    "generate_universe",
    "load_snapshot",
]
