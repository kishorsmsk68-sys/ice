"""Regression tests for safe synchronous WhatsApp dispatch."""

from ice.skills.whatsapp.kernel import WhatsAppKernel


class RecordingTransport:
    def __init__(self):
        self.calls = []

    async def send_text(self, recipient, text):
        self.calls.append((recipient, text))
        return "message-123"


class UncertainTransport:
    async def send_text(self, recipient, text):
        raise RuntimeError("desktop state could not be confirmed")


def test_repeated_action_id_sends_once_and_completes_outbox(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    kernel = WhatsAppKernel(str(tmp_path / "whatsapp.db"))
    transport = RecordingTransport()
    kernel._transport = transport

    first = kernel.execute_sync(
        "SEND_TEXT", "Ada", "hello", idempotency_key="act_same_request"
    )
    second = kernel.execute_sync(
        "SEND_TEXT", "Ada", "hello", idempotency_key="act_same_request"
    )

    assert first.success is True
    assert second.success is True
    assert second.operation_id == first.operation_id
    assert transport.calls == [("Ada", "hello")]

    row = kernel._db.fetchone(
        "SELECT state FROM outbox WHERE operation_id = ?", (first.operation_id,)
    )
    assert row["state"] == "MESSAGE_ID_OBTAINED"
    assert kernel._outbox_store.get_pending() == []


def test_uncertain_transport_outcome_is_not_left_ready_for_retry(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    kernel = WhatsAppKernel(str(tmp_path / "whatsapp.db"))
    kernel._transport = UncertainTransport()

    result = kernel.execute_sync(
        "SEND_TEXT", "Ada", "hello", idempotency_key="act_uncertain_request"
    )

    assert result.success is False
    assert "will not be retried automatically" in result.error
    row = kernel._db.fetchone(
        "SELECT state FROM outbox WHERE operation_id = ?", (result.operation_id,)
    )
    assert row["state"] == "UNKNOWN"
    assert kernel._outbox_store.get_pending() == []
