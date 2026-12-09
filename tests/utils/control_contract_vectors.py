"""Literal accepted contract vectors, shared by both builders' tests."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any, cast

IMPORTED_SOURCE_HASH = sha256(Path(__file__).read_bytes()).hexdigest()

try:
    from therapy.backup_receipts import (
        BackupBinding,
        BackupReceipt,
        _sign,  # pyright: ignore[reportPrivateUsage]
        verify_receipt,
    )
except ModuleNotFoundError:
    source = subprocess.check_output(["git", "show", "62e25f01:src/therapy/backup_receipts.py"], text=True)
    recorder = ModuleType("explorer_pinned_erase_recorder")
    sys.modules[recorder.__name__] = recorder
    exec(compile(source, "62e25f01:backup_receipts.py", "exec"), recorder.__dict__)
    BackupBinding, BackupReceipt = recorder.BackupBinding, recorder.BackupReceipt
    _sign, verify_receipt = recorder._sign, recorder.verify_receipt

TEST_KEY = b'control-contract-test-key-v1'
SERVER_ID = '55555555-5555-4555-8555-555555555555'
RECEIPT_ID = '66666666-6666-4666-8666-666666666666'
REQUEST_HMAC = 'd4716882487787c6e90d680c9281224499b0744bfb81bdd306c965103e2726d0'
RECEIPT_HMAC = 'a4bc373bfac63e6b716ce2f48cbb7c5373b6a45ed79bc943e227280c0306abdf'

VECTORS = (
    (
        BackupBinding(**cast(dict[str, Any], {'installation_id': '11111111-1111-4111-8111-111111111111', 'operation_id': '22222222-2222-4222-8222-222222222221', 'kind': 'delete_conversation', 'scope': '33333333-3333-4333-8333-333333333333', 'incarnation': '44444444-4444-4444-8444-444444444444', 'epoch': 7, 'mode': 'keep_knowledge', 'policy_version': 1})),
        b'{"epoch":7,"incarnation":"44444444-4444-4444-8444-444444444444","installation_id":"11111111-1111-4111-8111-111111111111","kind":"delete_conversation","mode":"keep_knowledge","operation_id":"22222222-2222-4222-8222-222222222221","policy_version":1,"scope":"33333333-3333-4333-8333-333333333333"}',
        '213199543244a3201b2f751ac1979511ab1b32804a0a2fa36e48243f04f54e07',
    ),
    (
        BackupBinding(**cast(dict[str, Any], {'installation_id': '11111111-1111-4111-8111-111111111111', 'operation_id': '22222222-2222-4222-8222-222222222222', 'kind': 'delete_conversation', 'scope': '33333333-3333-4333-8333-333333333333', 'incarnation': '44444444-4444-4444-8444-444444444444', 'epoch': 7, 'mode': 'remove_knowledge', 'policy_version': 1})),
        b'{"epoch":7,"incarnation":"44444444-4444-4444-8444-444444444444","installation_id":"11111111-1111-4111-8111-111111111111","kind":"delete_conversation","mode":"remove_knowledge","operation_id":"22222222-2222-4222-8222-222222222222","policy_version":1,"scope":"33333333-3333-4333-8333-333333333333"}',
        'e987af928414336699cf986846c4b67bea9ee4d2d9cee9eced5a4353d257e0b1',
    ),
    (
        BackupBinding(**cast(dict[str, Any], {'installation_id': '11111111-1111-4111-8111-111111111111', 'operation_id': '22222222-2222-4222-8222-222222222223', 'kind': 'erase_all', 'scope': '11111111-1111-4111-8111-111111111111', 'incarnation': '11111111-1111-4111-8111-111111111111', 'epoch': 7, 'mode': 'all', 'policy_version': 1})),
        b'{"epoch":7,"incarnation":"11111111-1111-4111-8111-111111111111","installation_id":"11111111-1111-4111-8111-111111111111","kind":"erase_all","mode":"all","operation_id":"22222222-2222-4222-8222-222222222223","policy_version":1,"scope":"11111111-1111-4111-8111-111111111111"}',
        '794966a5277a8d476f37aaf779d91044cb563428ebb982450b6e717b1a8d3e88',
    ),
)

def assert_vectors(record_encoder: Callable[[dict[str, Any]], str]) -> None:
    for binding, canonical, digest in VECTORS:
        assert binding.encoded.encode("utf-8") == canonical
        assert record_encoder(asdict(binding)).encode("utf-8") == canonical
        assert binding.digest == digest
        assert sha256(canonical).hexdigest() == digest
    binding = VECTORS[0][0]
    assert binding.authenticate(SERVER_ID, TEST_KEY) == REQUEST_HMAC
    actual = _sign(TEST_KEY, "receipt", SERVER_ID, binding.installation_id, binding.operation_id, binding.digest, RECEIPT_ID)
    assert actual == RECEIPT_HMAC
    receipt = BackupReceipt(SERVER_ID, binding.installation_id, binding.operation_id, binding.digest, RECEIPT_ID, RECEIPT_HMAC)
    assert verify_receipt(receipt, binding, server_id=SERVER_ID, auth_key=TEST_KEY)
