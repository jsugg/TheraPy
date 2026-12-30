"""The password minimum shown before registration and after a rejected submission."""

import re

SHORTEST_PASSWORD = "12345678"


def assert_password_minimum(message: str) -> None:
    assert re.findall(r"\d+", message) == [str(len(SHORTEST_PASSWORD))], message
