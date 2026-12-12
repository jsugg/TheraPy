from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import cast

import httpx


def rejects_reasoning_effort(response: httpx.Response) -> bool:
    if response.status_code != 400:
        return False

    try:
        decoded: object = response.json()
    except ValueError:
        error_message = response.text
    else:
        if isinstance(decoded, dict):
            raw_error: object = cast(dict[str, object], decoded).get("error", "")
        else:
            raw_error = decoded
        if isinstance(raw_error, dict):
            fields = cast(dict[str, object], raw_error)
            error_message = " ".join(
                str(fields.get(field, "")) for field in ("message", "param")
            )
        else:
            error_message = str(raw_error)

    message = error_message.casefold()
    if 'invalid think value: "none"' in message:
        return True
    return "reasoning_effort" in message and any(
        marker in message
        for marker in (
            "unsupported",
            "unknown",
            "unrecognized",
            "unexpected",
            "not supported",
            "not allowed",
            "invalid parameter",
            "invalid field",
        )
    )


async def post_ollama_completion(
    client: httpx.AsyncClient,
    url: str,
    payload: Mapping[str, object],
    *,
    headers: Mapping[str, str] | None = None,
    before_retry: Callable[[], Awaitable[None]] | None = None,
) -> tuple[httpx.Response, bool]:
    response = await client.post(url, json=dict(payload), headers=headers)
    if not rejects_reasoning_effort(response):
        return response, False

    fallback = dict(payload)
    fallback.pop("reasoning_effort", None)
    if before_retry is not None:
        await before_retry()
    return await client.post(url, json=fallback, headers=headers), True
