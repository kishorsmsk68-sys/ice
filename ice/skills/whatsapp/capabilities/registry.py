from typing import Optional, Dict
from ice.skills.whatsapp.models import CapabilityContract, CapabilityState
from ice.skills.whatsapp.state.repositories import CapabilityRepo

class CapabilityUnavailableError(Exception):
    pass

class CapabilityRegistry:
    def __init__(self, repo: CapabilityRepo):
        self.repo = repo
        self._init_defaults()

    def _init_defaults(self):
        defaults = [
            CapabilityContract(name="SEND_TEXT", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="SEND_MEDIA", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="SEND_VOICE_NOTE", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="OPEN_CHAT", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="IMAGE_SEND", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="DOCUMENT_SEND", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="VIDEO_SEND", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="REACTION", test_status=CapabilityState.TESTING, supported=True, verified=False),
            CapabilityContract(name="MESSAGE_SEARCH", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="SEARCH_MESSAGES", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="CONTACT_LOOKUP", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="FIND_CONTACT", test_status=CapabilityState.VERIFIED, supported=True, verified=True),
            CapabilityContract(name="GROUP_READ", test_status=CapabilityState.TESTING, supported=True, verified=False),
            CapabilityContract(name="GROUP_WRITE", test_status=CapabilityState.TESTING, supported=True, verified=False),
            CapabilityContract(name="RECEIPTS", test_status=CapabilityState.TESTING, supported=True, verified=False),
            CapabilityContract(name="PRESENCE", test_status=CapabilityState.EXPERIMENTAL, supported=True, verified=False),
            CapabilityContract(name="STATUS", test_status=CapabilityState.UNSUPPORTED, supported=False, verified=False),
            CapabilityContract(name="CALLS", test_status=CapabilityState.UNSUPPORTED, supported=False, verified=False)
        ]
        for contract in defaults:
            self.register(contract)

    def register(self, contract: CapabilityContract):
        self.repo.upsert(
            feature_name=contract.name,
            supported=contract.supported,
            verified=contract.verified,
            state=contract.test_status.value
        )

    def get(self, name: str) -> Optional[CapabilityContract]:
        row = self.repo.get(name)
        if not row:
            return None
        return CapabilityContract(
            name=row['feature_name'],
            supported=bool(row['supported']),
            verified=bool(row['verified']),
            test_status=CapabilityState(row['state'])
        )

    def is_supported(self, name: str) -> bool:
        contract = self.get(name)
        return contract is not None and contract.test_status != CapabilityState.UNSUPPORTED

    def is_verified(self, name: str) -> bool:
        contract = self.get(name)
        return contract is not None and contract.test_status == CapabilityState.VERIFIED

    def check(self, name: str):
        if not self.is_supported(name):
            raise CapabilityUnavailableError(f"Capability {name} is not supported.")

    def get_matrix(self) -> Dict[str, CapabilityState]:
        return {row['feature_name']: CapabilityState(row['state']) for row in self.repo.get_all()}
