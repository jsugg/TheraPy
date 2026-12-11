"""Typed access to dormant implementation hooks used by the erase unit fixtures."""
from __future__ import annotations

import sqlite3
from collections.abc import Callable
from typing import cast

from tests.suites.unit import test_data_operations as accepted
from therapy.backup_receipts import BackupRecorder
from therapy.data_operations import Control, DataOperations
from therapy.inference.service import InferenceService
from therapy.inference.supervisor import InferenceSupervisor


class EraseHarness(DataOperations):
    prepare_owned_runtime = DataOperations._prepare_owned_runtime
    configure_backup_verifier = DataOperations._configure_backup_verifier
    start_backup_wait = DataOperations._start_backup_wait
    backup_wait_status = DataOperations._backup_wait_status
    persist_backup_receipt = DataOperations._persist_backup_receipt
    request_backup_receipt = DataOperations._request_backup_receipt
    expire_backup_wait = DataOperations._expire_backup_wait
    backup_change_transaction = DataOperations._backup_change_transaction
    raw_transaction = DataOperations._transaction
    view = DataOperations._view
    connect = DataOperations._connect
    verified_backup = DataOperations._verified_backup
    owner_writer = DataOperations._owner_writer


class RecorderHarness(BackupRecorder):
    connect = BackupRecorder._connect
    receipt = BackupRecorder._receipt


class SupervisorHarness(InferenceSupervisor):
    spawn = InferenceSupervisor._spawn
    accept_ready_hello = InferenceSupervisor._accept_ready_hello
    cleanup = InferenceSupervisor._cleanup


class InferenceHarness(InferenceService):
    hello = InferenceService._hello

    @property
    def model_states(self) -> dict[str, str]:
        return self._model_states

    @model_states.setter
    def model_states(self, value: dict[str, str]) -> None:
        self._model_states = value


model_proofs = cast(Callable[[Control], tuple[dict[str, object], ...]], vars(accepted)['synthetic_proofs'])
model_workers = cast(Callable[[Control, tuple[dict[str, object], ...]], set[str]], vars(accepted)['verify_model_workers'])
model_store = cast(Callable[[sqlite3.Connection, Control, dict[str, object]], None], vars(accepted)['verify_model_store'])
