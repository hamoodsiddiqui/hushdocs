"""Private local storage of MCP session mappings."""

import os
import stat

import pytest

from mcp_rag.privacy import store
from mcp_rag.privacy.store import (
    TTL_SECONDS,
    forget,
    load_mapping,
    new_session_id,
    purge_expired,
    save_mapping,
    sessions_dir,
)


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(store.ENV_VAR, str(tmp_path / "state"))


def test_save_and_load_round_trip():
    save_mapping("s1", {"<PERSON_1>": "Jane Doe"})

    assert load_mapping("s1") == ("s1", {"<PERSON_1>": "Jane Doe"})


def test_files_and_folder_are_owner_only():
    path = save_mapping("s1", {"<PERSON_1>": "Jane"})

    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(sessions_dir()).st_mode) == 0o700


def test_latest_session_is_the_most_recently_updated():
    save_mapping("old", {"<A_1>": "a"}, now=1000)
    save_mapping("new", {"<B_1>": "b"}, now=2000)
    save_mapping("old", {"<A_1>": "a", "<A_2>": "c"}, now=3000)

    assert load_mapping(now=3000)[0] == "old"


def test_expired_sessions_are_deleted_and_not_loaded():
    save_mapping("s1", {"<A_1>": "a"}, now=0)

    with pytest.raises(LookupError, match="expired"):
        load_mapping(now=TTL_SECONDS + 1)
    assert not list(sessions_dir().glob("*.json"))


def test_updating_keeps_created_time_and_refreshes_ttl():
    save_mapping("s1", {"<A_1>": "a"}, now=0)
    save_mapping("s1", {"<A_1>": "a"}, now=TTL_SECONDS - 10)

    assert load_mapping("s1", now=TTL_SECONDS + 100)[1] == {"<A_1>": "a"}


def test_unknown_session_and_empty_store_raise():
    with pytest.raises(LookupError):
        load_mapping()
    with pytest.raises(LookupError, match="'nope'"):
        load_mapping("nope")


def test_session_id_cannot_escape_the_folder(tmp_path):
    secret = tmp_path / "state" / "secret.json"
    secret.parent.mkdir(parents=True)
    secret.write_text('{"session": "x", "mapping": {}, "updated": 1e18}')

    with pytest.raises(LookupError):
        load_mapping("../secret")


def test_forget_one_or_all():
    save_mapping("s1", {})
    save_mapping("s2", {})

    assert forget("s1") == 1
    assert forget() == 1
    assert forget() == 0


def test_purge_skips_live_and_removes_broken_files():
    save_mapping("live", {}, now=100)
    (sessions_dir() / "broken.json").write_text("{half")

    assert purge_expired(now=200) == 1
    assert [p.stem for p in sessions_dir().glob("*.json")] == ["live"]


def test_new_session_ids_are_unique_and_sortable():
    a, b = new_session_id(), new_session_id()

    assert a != b and len(a.split("-")) == 3


# --- restore / forget commands ---

from mcp_rag.search import main  # noqa: E402


def test_restore_command_uses_latest_session(capsys):
    save_mapping("s1", {"<PERSON_1>": "Jane Doe"})

    assert main(["restore", "Ask <PERSON_1> about <PERSON_2>."]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == "Ask Jane Doe about <PERSON_2>."
    assert "session s1" in captured.err


def test_restore_reads_stdin(capsys, monkeypatch):
    import io

    save_mapping("s1", {"<CUSTOM_1>": "Acme"})
    monkeypatch.setattr("sys.stdin", io.StringIO("<CUSTOM_1> agreed."))

    main(["restore", "--session", "s1"])

    assert capsys.readouterr().out.strip() == "Acme agreed."


def test_restore_without_sessions_fails_clearly(capsys):
    assert main(["restore", "x"]) == 1
    assert "No saved MCP session" in capsys.readouterr().out


def test_forget_command(capsys):
    save_mapping("s1", {})

    main(["forget"])

    assert "Deleted 1" in capsys.readouterr().out
