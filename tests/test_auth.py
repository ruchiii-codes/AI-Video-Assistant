import pytest

from utils.auth import get_app_password, is_correct_password, running_on_hugging_face

PASSWORD = "correct horse battery staple"


def test_correct_password_is_accepted():
    assert is_correct_password(PASSWORD, PASSWORD)


@pytest.mark.parametrize(
    "entered",
    ["", "wrong", "correct horse", PASSWORD + " ", PASSWORD.upper(), "correct hörse battery staple"],
)
def test_wrong_passwords_are_rejected(entered):
    assert not is_correct_password(entered, PASSWORD)


def test_unicode_password_works():
    assert is_correct_password("pässwörd-🎬", "pässwörd-🎬")


@pytest.mark.parametrize(("value", "expected"), [(None, None), ("", None), ("s3cret", "s3cret")])
def test_get_app_password_treats_empty_as_not_set(monkeypatch, value, expected):
    if value is not None:
        monkeypatch.setenv("APP_PASSWORD", value)

    assert get_app_password() == expected


@pytest.mark.parametrize("marker", [None, "HF_SPACE_ID", "SPACE_ID"])
def test_running_on_hugging_face_detects_space_variables(monkeypatch, marker):
    if marker:
        monkeypatch.setenv(marker, "owner/space")

    assert running_on_hugging_face() is (marker is not None)
