import hashlib

import pytest

from nsa_cassation.data.download import (
    RemoteFile,
    file_index,
    is_complete,
    missing_bytes,
    read_meta,
    select_files,
    sha256_of,
    write_meta,
)


def remote(n: int, size: int, sha256: str | None = "abc") -> RemoteFile:
    return RemoteFile(f"data/data_{n}.parquet", size, sha256)


def test_file_index_reads_the_number():
    assert file_index("data/data_0.parquet") == 0
    assert file_index("data/data_45.parquet") == 45


@pytest.mark.parametrize("path", ["data/data_x.parquet", "data_1.parquet", "data/data_1.csv"])
def test_file_index_rejects_unexpected_names(path):
    with pytest.raises(ValueError):
        file_index(path)


def test_select_files_orders_by_number_not_by_name():
    files = [remote(10, 5), remote(2, 5), remote(1, 5)]
    assert [f.path for f in select_files(files)] == [
        "data/data_1.parquet",
        "data/data_2.parquet",
        "data/data_10.parquet",
    ]


def test_select_files_limit_keeps_the_smallest():
    files = [remote(0, 300), remote(1, 100), remote(2, 200)]
    assert [f.path for f in select_files(files, limit=2)] == [
        "data/data_1.parquet",
        "data/data_2.parquet",
    ]


def test_sha256_of_matches_hashlib(tmp_path):
    path = tmp_path / "blob"
    path.write_bytes(b"skarga kasacyjna" * 1000)
    assert sha256_of(path, chunk_size=7) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_is_complete_needs_record_hash_and_size(tmp_path):
    file = remote(0, 4)
    local = tmp_path / file.path
    local.parent.mkdir()
    local.write_bytes(b"1234")
    recorded = {"files": {file.path: {"sha256": "abc"}}}

    assert is_complete(file, tmp_path, recorded)
    assert not is_complete(file, tmp_path, {})  # on disk but never verified
    assert not is_complete(file, tmp_path, {"files": {file.path: {"sha256": "other"}}})
    local.write_bytes(b"12")  # truncated after verification
    assert not is_complete(file, tmp_path, recorded)
    local.unlink()
    assert not is_complete(file, tmp_path, recorded)


def test_missing_bytes_counts_incomplete_files_in_full(tmp_path):
    done, todo = remote(0, 4), remote(1, 10)
    (tmp_path / "data").mkdir()
    (tmp_path / done.path).write_bytes(b"1234")
    (tmp_path / todo.path).write_bytes(b"123")  # partial
    meta = {"files": {done.path: {"sha256": "abc"}}}
    assert missing_bytes([done, todo], tmp_path, meta) == 10


def test_meta_round_trip(tmp_path):
    assert read_meta(tmp_path) == {}
    write_meta(tmp_path, {"revision": "abc", "files": {"ż": {"rows": 1}}})
    assert read_meta(tmp_path) == {"revision": "abc", "files": {"ż": {"rows": 1}}}
    assert not (tmp_path / "_meta.json.part").exists()
