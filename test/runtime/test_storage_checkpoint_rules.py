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

"""Persistent aligned checkpoints preserve natural Device/Host endpoints."""

import pytest

from tokenspeed.runtime.configs.checkpoints import CheckpointConfig


@pytest.mark.parametrize("role", ["prefill", "null", "decode"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("storage", [False, True])
def test_storage_production_and_endpoint_rules(role, enabled, storage):
    result = CheckpointConfig.resolve(
        in_forward=enabled, aligned_storage=storage, role=role, eviction_policy="lru"
    )
    aligned = storage and role != "decode"
    produces = (enabled or aligned) and role != "decode"
    assert result.production.in_forward == produces
    assert result.production.aligned_storage == aligned
    assert result.publication.filter_covered_endpoints == (
        enabled and role != "decode" and not aligned
    )
    assert result.publication.drop_short_prompt_end == (
        enabled and not aligned and role == "prefill"
    )
    assert result.retention.demote_superseded == (
        enabled and role != "decode" and not aligned
    )


def test_storage_rule_requires_its_explicit_opt_in_and_preserves_legacy_l3_rule():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(
        model="unused",
        kvstore_storage_backend="mooncake",
        enable_state_checkpoint_in_forward=True,
    )
    assert args.checkpoint_config.publication.filter_covered_endpoints
    assert not args.checkpoint_config.production.aligned_storage
    args.enable_l3_aligned_state_checkpoints = True
    assert args.checkpoint_config.production.aligned_storage
    assert not args.checkpoint_config.publication.filter_covered_endpoints
    assert not args.drops_short_prompt_end_checkpoints


def test_storage_producer_does_not_require_legacy_endpoint_filtering_flag():
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(
        model="unused",
        kvstore_storage_backend="mooncake",
        enable_l3_aligned_state_checkpoints=True,
        disaggregation_mode="prefill",
    )
    assert args.writes_state_checkpoints_in_forward
    assert not args.enable_state_checkpoint_in_forward
    assert not args.checkpoint_config.publication.filter_covered_endpoints


@pytest.mark.parametrize(
    "backend,prefix,role",
    [
        (None, True, "prefill"),
        ("mooncake", False, "prefill"),
        ("mooncake", True, "decode"),
    ],
)
def test_invalid_storage_producer_config_is_rejected_before_startup(
    backend, prefix, role
):
    from tokenspeed.runtime.utils.server_args import ServerArgs

    with pytest.raises(ValueError, match="enable-l3-aligned-state-checkpoints"):
        ServerArgs(
            model="unused",
            kvstore_storage_backend=backend,
            enable_prefix_caching=prefix,
            enable_l3_aligned_state_checkpoints=True,
            disaggregation_mode=role,
        )
