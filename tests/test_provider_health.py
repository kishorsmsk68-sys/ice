from ice.provider_health import ProviderCircuit


def test_provider_circuit_opens_after_bounded_failures():
    circuit = ProviderCircuit("test", failure_threshold=2, cooldown_s=60)

    assert circuit.allow() is True
    circuit.record_failure()
    assert circuit.allow() is True
    circuit.record_failure()
    assert circuit.allow() is False


def test_provider_circuit_closes_after_success():
    circuit = ProviderCircuit("test", failure_threshold=1, cooldown_s=60)
    circuit.record_failure()
    assert circuit.allow() is False

    circuit._open_until = 0
    assert circuit.allow() is True
    circuit.record_success()
    assert circuit.snapshot().consecutive_failures == 0
