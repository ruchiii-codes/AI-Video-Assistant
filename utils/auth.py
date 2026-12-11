"""Simple shared-password protection for the web app."""

import hmac
import os

# Seconds to wait after a wrong password: slows down guessing
WRONG_PASSWORD_DELAY = 1.0


def get_app_password() -> str | None:
    """The password from APP_PASSWORD (read at call time), or None if not set."""
    return os.getenv("APP_PASSWORD") or None


def running_on_hugging_face() -> bool:
    """Hugging Face sets these variables automatically inside every Space."""
    return bool(os.getenv("HF_SPACE_ID") or os.getenv("SPACE_ID"))


def is_correct_password(entered: str, expected: str) -> bool:
    """Compare in constant time, so response timing can't reveal the password."""
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))
