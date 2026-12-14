from hashlib import md5
from io import BytesIO
from tarfile import TarInfo, open as open_tar

import pytest

from benchmarks import loghub


@pytest.fixture
def thunderbird_archive(monkeypatch: pytest.MonkeyPatch) -> tuple[bytes, bytes]:
    contents = b"- 1123985957 2005.08.13 node timestamp host info daemon message\n"
    data = BytesIO()
    with open_tar(fileobj=data, mode="w:gz") as archive:
        member = TarInfo("Thunderbird.log")
        member.size = len(contents)
        archive.addfile(member, BytesIO(contents))
    compressed = data.getvalue()
    monkeypatch.setitem(loghub.LOGHUB_ARCHIVES, "thunderbird", (
        "Thunderbird.tar.gz", len(compressed), md5(compressed, usedforsecurity=False).hexdigest(),
    ))
    return compressed, contents


def test_verified_thunderbird_yields_log(
    monkeypatch: pytest.MonkeyPatch, thunderbird_archive: tuple[bytes, bytes],
) -> None:
    compressed, contents = thunderbird_archive
    monkeypatch.setattr(loghub, "urlopen", lambda url, *, timeout: BytesIO(compressed))

    with loghub.thunderbird_log(None) as stream:
        assert stream.read() == contents


@pytest.mark.parametrize("change", ["truncated", "wrong_digest", "oversized"])
def test_thunderbird_rejects_changed_download(
    monkeypatch: pytest.MonkeyPatch, thunderbird_archive: tuple[bytes, bytes], change: str,
) -> None:
    compressed, _ = thunderbird_archive
    downloads = {
        "truncated": compressed[:-1],
        "wrong_digest": compressed[:-1] + bytes([compressed[-1] ^ 1]),
        "oversized": compressed + b"\0",
    }
    monkeypatch.setattr(loghub, "urlopen", lambda url, *, timeout: BytesIO(downloads[change]))

    with pytest.raises(ValueError, match="Thunderbird.tar.gz: download"):
        with loghub.thunderbird_log(None):
            pytest.fail("The log was opened before the download was verified")
