"""Loading the user's masking rules from a TOML file."""

import pytest

from mcp_rag.privacy.masking import DEFAULT_FIELDS, mask_spans, term_spans
from mcp_rag.privacy.rules import ENV_VAR, MaskRules, config_path, load_rules


@pytest.fixture(autouse=True)
def no_env(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no real ~/.config file


def write(tmp_path, text):
    f = tmp_path / "mask.toml"
    f.write_text(text)
    return f


def test_full_file_is_loaded(tmp_path):
    f = write(tmp_path, '''
mask_terms = ["Acme Corp"]
keep_terms = ["Chris Voss"]
[patterns]
EMPLOYEE_ID = 'EMP-\\d{6}'
[fields]
"Passport no" = "PASSPORT"
''')
    rules = load_rules(f)

    assert rules.terms == ("Acme Corp",)
    assert rules.never == ("Chris Voss",)
    assert rules.patterns == {"EMPLOYEE_ID": r"EMP-\d{6}"}
    assert rules.fields == {**DEFAULT_FIELDS, "Passport no": "PASSPORT"}


def test_default_fields_can_be_switched_off(tmp_path):
    rules = load_rules(write(tmp_path, 'use_default_fields = false\n[fields]\n"Ref" = "REF"\n'))

    assert rules.fields == {"Ref": "REF"}


def test_no_file_at_default_location_gives_builtin_rules():
    assert load_rules() == MaskRules()


def test_missing_explicit_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Mask config not found"):
        load_rules(tmp_path / "nope.toml")


def test_env_var_names_the_file_and_must_exist(tmp_path, monkeypatch):
    f = write(tmp_path, 'mask_terms = ["X Corp"]\n')
    monkeypatch.setenv(ENV_VAR, str(f))
    assert load_rules().terms == ("X Corp",)

    monkeypatch.setenv(ENV_VAR, str(tmp_path / "missing.toml"))
    with pytest.raises(FileNotFoundError):
        load_rules()


def test_default_path_is_under_user_config():
    assert config_path().parts[-3:] == (".config", "mcp-rag", "mask.toml")


@pytest.mark.parametrize(
    "text, message",
    [
        ("mask_term = ['typo']", "unknown setting"),
        ("mask_terms = 'Acme'", "list of strings"),
        ("mask_terms = [1]", "list of strings"),
        ("use_default_fields = 'yes'", "true or false"),
        ("[patterns]\nemp = 'x'", "pattern name"),
        ("[patterns]\nEMP = 'EMP-(\\\\d'", "not a valid regex"),
        ("[fields]\nAddress = 'address'", "field kind"),
        ("[fields]\nAddress = 3", "map names to strings"),
        ("mask_terms = [", "not valid TOML"),
    ],
)
def test_bad_files_fail_loudly_naming_the_file(tmp_path, text, message):
    f = write(tmp_path, text)

    with pytest.raises(ValueError, match=message) as err:
        load_rules(f)
    assert str(f) in str(err.value)


def test_with_extras_adds_per_question_terms_without_changing_original():
    rules = MaskRules(terms=("Acme",), never=("Voss",))

    extra = rules.with_extras(mask=["Falcon"], keep=["Oslo"])

    assert extra.terms == ("Acme", "Falcon") and extra.never == ("Voss", "Oslo")
    assert rules.terms == ("Acme",)


def test_as_kwargs_feeds_mask_spans_pipeline():
    rules = MaskRules(terms=("Acme Corp",), never=("Acme Corp",))
    kw = rules.as_kwargs()
    text = "Acme Corp"

    masked, _ = mask_spans(text, term_spans(text, kw["terms"]), never=kw["never"])

    assert masked == "Acme Corp"
    assert set(kw) == {"terms", "never", "patterns", "fields", "detector", "kinds", "people"}


def test_example_file_in_repo_is_valid():
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "mask.example.toml"
    rules = load_rules(example)

    assert "Acme Corp" in rules.terms and "EMPLOYEE_ID" in rules.patterns


def test_detector_setting(tmp_path):
    assert load_rules(write(tmp_path, 'detector = "presidio+gliner"\n')).detector == "presidio+gliner"
    assert load_rules(write(tmp_path, "")).detector == "auto"
    with pytest.raises(ValueError, match="detector must be one of"):
        load_rules(write(tmp_path, 'detector = "regex"\n'))


def test_none_detector_setting(tmp_path):
    assert load_rules(write(tmp_path, 'detector = "none"\n')).detector == "none"


def test_mask_kinds_unset_means_all(tmp_path):
    rules = load_rules(write(tmp_path, ""))

    assert rules.kinds is None and rules.as_kwargs()["kinds"] is None


def test_mask_kinds_are_read(tmp_path):
    rules = load_rules(write(tmp_path, 'mask_kinds = ["PERSON", "EMAIL_ADDRESS"]\n'))

    assert rules.kinds == {"PERSON", "EMAIL_ADDRESS"}
    assert rules.as_kwargs()["kinds"] == ["EMAIL_ADDRESS", "PERSON"]


def test_mask_kinds_cover_the_detectors_other_names(tmp_path):
    # Presidio says STREET_ADDRESS where GLiNER says ADDRESS.
    rules = load_rules(write(tmp_path, 'mask_kinds = ["ADDRESS"]\n'))

    assert rules.kinds == {"ADDRESS", "STREET_ADDRESS"}


def test_unknown_mask_kind_is_refused(tmp_path):
    # A typo must not silently stop masking the kind that was meant.
    with pytest.raises(ValueError, match="unknown mask_kinds \\['EMAIL'\\]"):
        load_rules(write(tmp_path, 'mask_kinds = ["PERSON", "EMAIL"]\n'))


def test_mask_kinds_must_be_a_list(tmp_path):
    with pytest.raises(ValueError, match="mask_kinds must be a list"):
        load_rules(write(tmp_path, 'mask_kinds = "PERSON"\n'))


def test_narrowing_warning():
    assert MaskRules().narrowing_warning() is None
    assert "no PII detector" in MaskRules(detector="none").narrowing_warning()
    warning = MaskRules(kinds=frozenset({"PERSON"})).narrowing_warning()
    assert "only these detected kinds are masked: PERSON" in warning


def test_people_setting_is_read_and_warned_about_without_names(tmp_path):
    file = tmp_path / "mask.toml"
    file.write_text('people = ["Jane Doe"]', encoding="utf-8")
    rules = load_rules(file)
    assert rules.people == ("Jane Doe",) and rules.as_kwargs()["people"] == ["Jane Doe"]
    assert "chosen people" in rules.narrowing_warning() and "Jane" not in rules.narrowing_warning()


def test_people_empty_means_everyone(tmp_path):
    file = tmp_path / "mask.toml"
    file.write_text("people = []", encoding="utf-8")
    assert load_rules(file).people == () and load_rules(file).narrowing_warning() is None


@pytest.mark.parametrize("value", ['[""]', '["jane doe"]', '"Jane Doe"'])
def test_people_that_would_mask_nobody_are_refused(tmp_path, value):
    file = tmp_path / "mask.toml"
    file.write_text(f"people = {value}", encoding="utf-8")
    with pytest.raises(ValueError, match="people"):
        load_rules(file)


def test_narrowing_warning_lists_every_narrowing():
    text = MaskRules(detector="none", people=("Jane Doe",)).narrowing_warning()
    assert "no PII detector" in text and "chosen people" in text
