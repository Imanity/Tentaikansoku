from __future__ import annotations

from pathlib import Path

import numpy as np

from tentaikansoku.core.io.fingerprint import ID_LENGTH, file_fingerprint


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def test_fingerprint_is_content_based(tmp_path: Path) -> None:
    data = np.random.default_rng(0).bytes(5 << 20)
    a = _write(tmp_path / "a.ARW", data)
    (tmp_path / "moved").mkdir()
    b = _write(tmp_path / "moved" / "renamed.ARW", data)
    assert file_fingerprint(a) == file_fingerprint(b)
    assert len(file_fingerprint(a)) == ID_LENGTH
    assert all(c in "0123456789abcdef" for c in file_fingerprint(a))


def test_fingerprint_sees_header_tail_and_size(tmp_path: Path) -> None:
    data = bytearray(np.random.default_rng(1).bytes(5 << 20))
    base = file_fingerprint(_write(tmp_path / "base", bytes(data)))
    for pos in (0, len(data) - 1):
        changed = bytearray(data)
        changed[pos] ^= 0xFF
        assert file_fingerprint(_write(tmp_path / f"c{pos}", bytes(changed))) != base
    assert file_fingerprint(_write(tmp_path / "longer", bytes(data) + b"\0")) != base


def test_small_files_are_hashed_entirely(tmp_path: Path) -> None:
    a = file_fingerprint(_write(tmp_path / "a", b"x" * 1000 + b"a"))
    b = file_fingerprint(_write(tmp_path / "b", b"x" * 1000 + b"b"))
    assert a != b
