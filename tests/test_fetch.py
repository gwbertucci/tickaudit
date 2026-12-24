"""Downloading, against a made-up tree on disk. No test goes to the network."""

import hashlib

import pytest

from tickaudit import cli, fetch


def _publish(tree, path, content):
    target = tree / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    checksum = f"{hashlib.sha256(content).hexdigest()}  {target.name}\n"
    target.with_name(target.name + ".CHECKSUM").write_text(checksum)


@pytest.fixture
def source(tmp_path):
    tree = tmp_path / "source"
    for path in fetch.paths():
        _publish(tree, path, path.encode())
    return tree


def test_the_thirty_pair_days():
    paths = list(fetch.paths())
    assert len(paths) == len(set(paths)) == 90
    assert "spot/daily/klines/LTCUSDT/1m/LTCUSDT-1m-2023-03-24.zip" in paths


def test_fetch_resumes_and_rejects_damage(source, tmp_path, monkeypatch):
    root = tmp_path / "data"
    first = next(iter(fetch.paths()))
    leftover = root / (first + ".part")
    leftover.parent.mkdir(parents=True)
    leftover.write_bytes(b"half a download")

    assert fetch.fetch_all(root, source.as_uri()) == []
    assert (root / first).read_bytes() == first.encode()

    asked = []
    get = fetch._get

    def counted(url):
        asked.append(url)
        return get(url)

    monkeypatch.setattr(fetch, "_get", counted)
    assert fetch.fetch_all(root, source.as_uri()) == []
    assert asked == []  # a second run fetches nothing

    (root / first).write_bytes(b"damaged")
    assert fetch.fetch_all(root, source.as_uri()) == []
    assert (root / first).read_bytes() == first.encode()

    (root / first).unlink()
    (source / first).write_bytes(b"damaged at the source")
    assert fetch.fetch_all(root, source.as_uri()) == [first]
    assert not (root / first).exists()


@pytest.mark.parametrize("damage", [b"", b"\xff\xfe\x00", b"0" * 64 + b"  x.zip\n"])
def test_damaged_local_checksum_is_fetched_again(source, tmp_path, damage):
    root = tmp_path / "data"
    assert fetch.fetch_all(root, source.as_uri()) == []
    first = next(iter(fetch.paths()))
    checksum = root / (first + ".CHECKSUM")
    good = checksum.read_bytes()
    checksum.write_bytes(damage)
    assert fetch.fetch_all(root, source.as_uri()) == []
    assert checksum.read_bytes() == good


def test_a_published_checksum_that_is_no_checksum_is_not_saved(source, tmp_path):
    root = tmp_path / "data"
    first = next(iter(fetch.paths()))
    (source / (first + ".CHECKSUM")).write_text("<html>try later</html>")
    assert fetch.fetch_all(root, source.as_uri()) == [first]
    assert not (root / (first + ".CHECKSUM")).exists()


def test_command_exit_status(tmp_path, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(fetch, "fetch_all", lambda root: seen.append(root) or [])
    assert cli.main(["fetch"]) == 0
    assert seen[-1].as_posix() == "data/binance-vision"
    monkeypatch.setattr(fetch, "fetch_all", lambda root: ["spot/x.zip"])
    assert cli.main(["fetch", "--root", str(tmp_path)]) == 1
    assert "spot/x.zip" in capsys.readouterr().out


def test_requests_name_the_kit(monkeypatch):
    seen = []

    def urlopen(request, timeout):
        seen.append(request.get_header("User-agent"))
        raise OSError("offline")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    with pytest.raises(OSError):
        fetch._get("https://example.invalid/x")
    assert seen == ["tickaudit"]


def test_a_stopped_write_leaves_nothing_under_the_real_name(tmp_path, monkeypatch):
    def stopped(path, content):
        with open(path, "wb") as handle:
            handle.write(content[:3])
        raise KeyboardInterrupt

    monkeypatch.setattr(fetch.Path, "write_bytes", stopped)
    with pytest.raises(KeyboardInterrupt):
        fetch._write(tmp_path / "x.zip", b"a whole download")
    assert not (tmp_path / "x.zip").exists()


def test_one_failed_file_is_one_file(monkeypatch, capsys):
    monkeypatch.setattr(fetch, "fetch_all", lambda root: ["spot/x.zip"])
    assert cli.main(["fetch"]) == 1
    assert "1 file could not be downloaded or verified" in capsys.readouterr().out


def test_ctrl_c_during_a_download(monkeypatch, capsys):
    def interrupted(root):
        raise KeyboardInterrupt

    monkeypatch.setattr(fetch, "fetch_all", interrupted)
    assert cli.main(["fetch"]) == 130
    assert capsys.readouterr().err == "tickaudit: stopped\n"
