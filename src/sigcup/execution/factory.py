"""Write-client factory: the ONLY way app code obtains SIG write clients.

``clients._sig_write`` may be imported only from ``execution/`` and ``ops/kill_switch.py``
(tests/test_import_guard.py). The app wires executors through this function so that it
never imports the write module itself.
"""

from __future__ import annotations

from collections.abc import Mapping

from sigcup.clients._sig_write import SigWriteClient
from sigcup.clients.sig_client import SigHttp
from sigcup.core.models import KeyName
from sigcup.execution.executor import WriteClient


def build_write_clients(
    https: Mapping[KeyName, SigHttp], tournament_id: str
) -> dict[str, WriteClient]:
    """One ``SigWriteClient`` per key, sharing that key's ``SigHttp`` (and so its token
    bucket) with the key's read client. Keyed by ``KeyName.value`` (the executor's key)."""
    if not tournament_id:
        raise ValueError("tournament_id is required for write clients")
    return {k.value: SigWriteClient(http, tournament_id) for k, http in https.items()}


__all__ = ["build_write_clients"]
