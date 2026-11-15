"""Runtime-only regression checks: isolated accounting and loopback mocks."""
import socket
import pytest


@pytest.fixture(autouse=True)
def isolated_runtime_test(monkeypatch, tmp_path):
    # Mock providers need to reach the accounting path rather than its offline gate.
    # Real upstream network access remains forbidden independently of that flag.
    monkeypatch.setenv('AGENT_OFFLINE_ONLY', '0')
    monkeypatch.setenv('AGENT_BUDGET_FILE', str(tmp_path / 'isolated-budget.json'))
    connect = socket.socket.connect

    def loopback_only(sock, address):
        if isinstance(address, tuple) and address[0] not in {'127.0.0.1', '::1', 'localhost'}:
            raise AssertionError('Unit tests may only connect to loopback mocks')
        return connect(sock, address)

    monkeypatch.setattr(socket.socket, 'connect', loopback_only)
