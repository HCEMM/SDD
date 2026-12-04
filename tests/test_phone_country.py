import phonenumbers
import pytest

from sdd import engine
from sdd.cli import parser


def example_phone(region):
    number = phonenumbers.example_number_for_type(
        region,
        phonenumbers.PhoneNumberType.FIXED_LINE,
    )
    assert number is not None
    assert phonenumbers.is_valid_number(number)

    return phonenumbers.format_number(
        number,
        phonenumbers.PhoneNumberFormat.INTERNATIONAL,
    )


@pytest.fixture(autouse=True)
def configure_phone_detector(monkeypatch):
    monkeypatch.setattr(
        engine,
        "ENABLED_DETECTORS",
        frozenset({"phone"}),
    )
    monkeypatch.setattr(engine, "PHONE_REGION", "GB")
    monkeypatch.setattr(engine, "PHONE_COUNTRY", None)


def test_default_does_not_filter_countries():
    gb = example_phone("GB")
    hu = example_phone("HU")

    text = f"Phone: {gb}\nPhone: {hu}"
    findings = engine.find_structured(text)

    assert len(findings) == 2


def test_filter_only_gb(monkeypatch):
    monkeypatch.setattr(engine, "PHONE_COUNTRY", "GB")

    gb = example_phone("GB")
    hu = example_phone("HU")

    text = f"Phone: {gb}\nPhone: {hu}"
    findings = engine.find_structured(text)

    assert len(findings) == 1
    assert findings[0][1] == gb


def test_filter_only_hu(monkeypatch):
    monkeypatch.setattr(engine, "PHONE_COUNTRY", "HU")

    gb = example_phone("GB")
    hu = example_phone("HU")

    text = f"Phone: {gb}\nPhone: {hu}"
    findings = engine.find_structured(text)

    assert len(findings) == 1
    assert findings[0][1] == hu


def test_phone_country_cli_option():
    args = parser().parse_args(
        [
            "scan",
            "/tmp/synthetic",
            "--phone-region",
            "GB",
            "--phone-country",
            "GB",
        ]
    )

    assert args.phone_region == "GB"
    assert args.phone_country == "GB"