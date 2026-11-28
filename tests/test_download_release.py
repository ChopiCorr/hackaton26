"""Exercise dataset installation with a local HTTP server and small ZIP fixtures."""

import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from backend.data.download_release import MARKER_NAME, install_release


@pytest.fixture
def release_server(tmp_path):
    state = {"body": b"", "requests": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"] += 1
            self.send_response(200)
            self.end_headers()
            self.wfile.write(state["body"])

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def publish(entries=None, checksum=None):
        content = b"voltage_v,current_a\n3.7,-1\n"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name, value in (
                entries or {"data/processed/sample.csv": content}
            ).items():
                archive.writestr(name, value)
        state["body"] = buffer.getvalue()
        manifest = tmp_path / "release.json"
        manifest.write_text(
            json.dumps(
                {
                    "version": "test-v1",
                    "url": f"http://127.0.0.1:{server.server_port}/datasets.zip",
                    "sha256": checksum or hashlib.sha256(state["body"]).hexdigest(),
                    "files": {"processed/sample.csv": len(content)},
                }
            ),
            encoding="utf-8",
        )
        return manifest

    yield publish, state
    server.shutdown()
    server.server_close()
    thread.join()


def test_install_cache_and_repair(release_server, tmp_path):
    publish, state = release_server
    manifest = publish()
    data = tmp_path / "data"
    assert install_release(manifest, data)
    sample = data / "processed/sample.csv"
    assert sample.read_text().startswith("voltage_v,current_a")
    assert not (data / "data").exists()
    assert (data / MARKER_NAME).is_file()

    assert not install_release(manifest, data)
    assert state["requests"] == 1

    sample.unlink()
    assert install_release(manifest, data)
    assert state["requests"] == 2
    assert sample.is_file()
    assert install_release(manifest, data, force=True)
    assert state["requests"] == 3


def test_bad_checksum_preserves_existing_data(release_server, tmp_path):
    publish, _ = release_server
    data = tmp_path / "data"
    install_release(publish(), data)
    sample = data / "processed/sample.csv"
    previous = sample.read_bytes()
    marker = (data / MARKER_NAME).read_bytes()

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        install_release(publish(checksum="0" * 64), data, force=True)

    assert sample.read_bytes() == previous
    assert (data / MARKER_NAME).read_bytes() == marker
    assert not list(data.glob(".download-*"))


@pytest.mark.parametrize(
    "entries",
    [
        {"data/../../outside.csv": b"invalid"},
        {"processed/sample.csv": b"invalid"},
        {"data/processed/unexpected.csv": b"invalid"},
    ],
)
def test_invalid_archive_is_not_installed(release_server, tmp_path, entries):
    publish, _ = release_server
    data = tmp_path / "data"
    with pytest.raises(ValueError):
        install_release(publish(entries=entries), data)
    assert not (data / MARKER_NAME).exists()
    assert not (tmp_path / "outside.csv").exists()
    assert not list(data.iterdir())


def test_failed_extraction_is_not_marked_complete(
    release_server, tmp_path, monkeypatch
):
    publish, _ = release_server
    original_open = Path.open

    def fail_output(path, mode="r", *args, **kwargs):
        if mode == "wb" and path.name == "sample.csv":
            raise OSError("Simulated full disk")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_output)
    data = tmp_path / "data"
    with pytest.raises(OSError, match="full disk"):
        install_release(publish(), data)
    assert not (data / MARKER_NAME).exists()
    assert not list(data.iterdir())
