# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""3FS index endpoint settings, independent of device construction."""

import pytest

from tokenspeed.runtime.cache.l3.config import Hf3fsStoreSettings


def settings(**overrides):
    return Hf3fsStoreSettings.resolve(
        {
            "hf3fs": {
                "directory": "/3fs/task",
                "library": "/usr/lib/libhf3fs_api_shared.so",
                **overrides,
            }
        },
        group_kinds=("full_history", "state"),
    )


def test_fixed_http_origin_keeps_the_existing_mode():
    result = settings(metadata_server_url="http://127.0.0.1:29572")
    assert result.metadata_server_url == "http://127.0.0.1:29572"
    assert result.metadata_discovery_library is None


def test_etcd_uses_an_independent_namespace_and_preserves_inputs():
    result = settings(
        metadata_server_url="etcd://https://first:4001;https://second:4001",
        metadata_cluster_id="hf3fs-example",
        metadata_discovery_library="/opt/mooncake/libtokenspeed_mooncake_discovery.so",
    )
    assert result.metadata_cluster_id == "hf3fs-example"
    assert result.metadata_server_url == "etcd://https://first:4001;https://second:4001"


@pytest.mark.parametrize(
    "entry",
    [
        "etcd://",
        "etcd://http://first:4001;",
        "etcd://https://user:pass@first:4001",
        "etcd://https://first:4001/path",
    ],
)
def test_invalid_discovery_origins_are_refused(entry):
    with pytest.raises(ValueError, match="origins"):
        settings(
            metadata_server_url=entry, metadata_discovery_library="/opt/discovery.so"
        )


def test_store_election_namespace_cannot_be_reused():
    with pytest.raises(ValueError, match="hf3fs-"):
        settings(
            metadata_server_url="etcd://http://first:4001",
            metadata_cluster_id="mooncake_cluster",
        )


def test_etcd_discovery_reuses_the_existing_certificate_directory(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MOONCAKE_ETCD_CERT_DIR", str(tmp_path))
    for variable, name in (
        ("MOONCAKE_ETCD_CA_CERT", "ca.crt"),
        ("MOONCAKE_ETCD_CLIENT_CERT", "client.crt"),
        ("MOONCAKE_ETCD_CLIENT_KEY", "client.key"),
    ):
        monkeypatch.delenv(variable, raising=False)
        (tmp_path / name).write_text("test certificate selection")
    settings(
        metadata_server_url="etcd://https://first:4001",
        metadata_discovery_library="/opt/discovery.so",
    )
    import os

    assert os.environ["MOONCAKE_ETCD_CLIENT_KEY"] == str(tmp_path / "client.key")
