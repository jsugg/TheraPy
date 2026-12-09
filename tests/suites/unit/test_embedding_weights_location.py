from pathlib import Path

import pytest

from therapy.accounts.catalog import Catalog
from therapy.knowledge.embeddings import (
    _weights_root,  # pyright: ignore[reportPrivateUsage]
)


def test_an_invited_account_shares_the_deployments_embedding_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("THERAPY_EMBEDDINGS_CACHE_DIR", raising=False)
    catalog = Catalog(tmp_path)
    token, _ = catalog.create_invitation(ttl_seconds=3600)
    member = catalog.sign_in_with_provider(
        "https://issuer.test", "g", None, invitation=token
    )
    member_root = catalog.account_root(member)
    assert member_root is not None

    assert _weights_root(member_root) == tmp_path / "models" / "embeddings"
    assert _weights_root(tmp_path) == tmp_path / "models" / "embeddings"
