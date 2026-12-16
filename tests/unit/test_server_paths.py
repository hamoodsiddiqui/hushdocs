"""Which files the MCP index_document tool may read."""

import os

import pytest

from mcp_rag.server import ALLOWED_DIRS_ENV, check_path, default_allowed_dirs


def test_pdf_inside_allowed_folder_is_accepted(tmp_path):
    pdf = tmp_path / "docs" / "a.pdf"
    pdf.parent.mkdir()
    pdf.write_bytes(b"%PDF-1.4")

    assert check_path(str(pdf), [tmp_path.resolve()]) == pdf.resolve()


def test_outside_allowed_folder_is_refused(tmp_path):
    with pytest.raises(ValueError, match="outside the allowed folders"):
        check_path("/etc/hosts.pdf", [tmp_path.resolve()])


def test_dot_dot_cannot_escape(tmp_path):
    inside = tmp_path / "allowed"
    inside.mkdir()
    secret = tmp_path / "secret.pdf"
    secret.write_bytes(b"%PDF")

    with pytest.raises(ValueError, match="outside"):
        check_path(str(inside / ".." / "secret.pdf"), [inside.resolve()])


def test_symlink_pointing_outside_is_refused(tmp_path):
    inside = tmp_path / "allowed"
    inside.mkdir()
    target = tmp_path / "secret.pdf"
    target.write_bytes(b"%PDF")
    (inside / "link.pdf").symlink_to(target)

    with pytest.raises(ValueError, match="outside"):
        check_path(str(inside / "link.pdf"), [inside.resolve()])


def test_non_pdf_and_missing_files(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="not a .pdf"):
        check_path(str(tmp_path / "notes.txt"), [tmp_path.resolve()])
    with pytest.raises(FileNotFoundError):
        check_path(str(tmp_path / "missing.pdf"), [tmp_path.resolve()])


def test_allowed_dirs_from_env_or_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv(ALLOWED_DIRS_ENV, f"{tmp_path}{os.pathsep}{tmp_path / 'b'}")
    assert default_allowed_dirs() == [tmp_path.resolve(), (tmp_path / "b").resolve()]

    monkeypatch.delenv(ALLOWED_DIRS_ENV)
    monkeypatch.chdir(tmp_path)
    assert default_allowed_dirs() == [tmp_path.resolve()]
