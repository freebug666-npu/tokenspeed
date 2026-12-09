// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "cache/coordinator/storage_queries.h"
#include "core/profile_span.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <limits>
#include <numeric>
#include "cache/coordinator/recovery_route.h"
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/tier/peer.h"
#include "utils.h"

namespace tokenspeed {

StorageQueryProgress::StorageQueryProgress(StorageQuery query)
    : inventory{std::move(query)}, results(inventory.keys.size(), Result::Unknown) {
    _assert(inventory.key_tokens.size() == inventory.keys.size() &&
                inventory.key_boundaries.size() == inventory.keys.size(),
            "Each query key needs its span and candidate boundary");
    by_key.reserve(inventory.keys.size());
    for (std::size_t i = 0; i < inventory.keys.size(); ++i) by_key.emplace(inventory.keys[i], i);
}

void StorageQueryProgress::Complete(std::span<const CacheKey> hits) {
    const std::unordered_set<CacheKey, CacheKeyHash> present(hits.begin(), hits.end());
    for (const auto index : pending) {
        results[index] = present.contains(inventory.keys[index]) ? Result::Hit : Result::Miss;
    }
    pending.clear();
}

std::vector<CacheKey> StorageQueryProgress::Hits() const {
    std::vector<CacheKey> hits;
    for (std::size_t i = 0; i < results.size(); ++i)
        if (results[i] == Result::Hit) hits.push_back(inventory.keys[i]);
    return hits;
}

template <typename Visit>
void StorageQueries::forEachStorageDependency(const PrefixProbe::Tier& probe,
                                              std::span<const std::vector<CacheKey>> group_keys,
                                              std::int32_t floor_tokens, const Visit& visit) const {
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        // A State group's hits count from page 0 (PrefixProbe::Tier).
        const auto begin = store_.GroupIsState(i) ? 0
                                                  : floor_tokens / store_.PrefixGranularity() *
                                                        store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
        for (std::size_t j = 0; j < probe.per_group[i].hits.size(); ++j) {
            if (probe.per_group[i].hits[j]) {
                visit(group_keys[i][static_cast<std::size_t>(begin) + j], begin + static_cast<std::int32_t>(j));
            }
        }
        if (!probe.tail) continue;
        const auto& tail = *probe.tail;
        const auto full_blocks =
            probe.full_page_tokens /
            (store_.GroupIsState(i) ? store_.PrefixGranularity() : store_.Geometry()[i].BlockGranularity());
        for (std::size_t j = 0; j < tail.per_group[i].hits.size(); ++j) {
            if (tail.per_group[i].hits[j]) {
                visit(tail.group_keys[i][j], full_blocks + static_cast<std::int32_t>(j));
            }
        }
    }
}

StorageQuery StorageQueries::SharedPrefixKeys(const PromptPrefix& prompt, std::size_t max_keys) const {
    StorageQuery result;
    auto plan = SharedPrefixObjects(prompt, max_keys);
    result.max_tokens = plan.max_tokens;
    result.keys.reserve(plan.objects.size());
    for (auto& object : plan.objects) result.keys.push_back(std::move(object.key));
    return result;
}

StoragePrefixPlan StorageQueries::SharedPrefixObjects(const PromptPrefix& prompt, std::size_t max_keys) const {
    StoragePrefixPlan result;
    if (prompt.max_tokens <= 0) return result;
    const auto full_tokens = prompt.max_tokens / store_.PrefixGranularity() * store_.PrefixGranularity();
    const auto tail_tokens = prompt.max_tokens - full_tokens;
    if (static_cast<std::size_t>(full_tokens / store_.PrefixGranularity()) > prompt.prefix_hashes.size() ||
        (tail_tokens && (!prompt.tail || prompt.tail->tail_tokens != tail_tokens)))
        return result;
    const auto add = [&](CacheKey key, std::int32_t slot) {
        if (result.objects.size() == max_keys) return false;
        result.objects.push_back({std::move(key), slot});
        return true;
    };
    for (const auto i : store_.MatchOrder()) {
        const auto& group = store_.Groups()[i];
        if (store_.GroupIsState(i)) {
            if (prompt.max_tokens % group.Spec().checkpoint_granularity != 0) return {};
            const ContentHash hash =
                tail_tokens ? prompt.tail->hash
                            : ContentHash{prompt.prefix_hashes[full_tokens / store_.PrefixGranularity() - 1]};
            if (!add(CacheKey{.group_id = group.Id(), .content_hash = hash, .page_offset = 0}, kPeerStateSlot)) {
                result.max_tokens = -1;
                return result;
            }
            continue;
        }
        const auto grain = store_.Geometry()[i].BlockGranularity();
        const auto per_prefix = store_.PrefixGranularity() / grain;
        const auto full_blocks = full_tokens / grain;
        std::int32_t first = 0;
        if (!group.Matcher().IsPrefixClosed()) {
            const auto window = store_.SlidingWindowBlocks(static_cast<std::int32_t>(i), prompt.max_tokens);
            first = window.first;
            const auto sink = store_.SinkBlocksBelow(static_cast<std::int32_t>(i), window);
            for (auto block = sink.first; block < std::min(sink.past_end, full_blocks); ++block) {
                if (!add(CacheKey{.group_id = group.Id(),
                                  .content_hash = ContentHash{prompt.prefix_hashes[block / per_prefix]},
                                  .page_offset = block % per_prefix},
                         block)) {
                    result.max_tokens = -1;
                    return result;
                }
            }
        }
        for (auto block = first; block < full_blocks; ++block) {
            if (!add(CacheKey{.group_id = group.Id(),
                              .content_hash = ContentHash{prompt.prefix_hashes[block / per_prefix]},
                              .page_offset = block % per_prefix},
                     block)) {
                result.max_tokens = -1;
                return result;
            }
        }
        if (tail_tokens) {
            const auto keys = store_.TailKeysForGroup(i, prompt.tail->hash, tail_tokens);
            for (std::size_t j = 0; j < keys.size(); ++j) {
                if (full_blocks + static_cast<std::int32_t>(j) < first) continue;
                if (!add(keys[j], full_blocks + static_cast<std::int32_t>(j))) {
                    result.max_tokens = -1;
                    return result;
                }
            }
        }
    }
    result.max_tokens = prompt.max_tokens;
    return result;
}

StoragePrefixInventory StorageQueries::PrefixQueryInventory(const PromptPrefix& prompt) const {
    ProfileSpan span{"StorageQueries::PrefixQueryInventory"};
    const auto page_size = store_.PrefixGranularity();
    if (prompt.max_tokens <= 0 || prompt.max_tokens % page_size != 0) return {};
    const auto pages = static_cast<std::size_t>(prompt.max_tokens / page_size);
    if (pages > prompt.prefix_hashes.size()) return {};
    const auto local = prober_.ProbePromptPrefix(prompt);
    const auto floor = std::max(local.device.num_common_tokens, local.host.num_common_tokens);
    std::vector<ContentHash> hashes;
    hashes.reserve(pages);
    for (const auto& hash : prompt.prefix_hashes.first(pages)) hashes.emplace_back(hash);
    auto inventory = PrefixQueryObjects(prompt, hashes, floor);
    auto checkpoints = CheckpointQueryIndices(prompt, hashes, floor, inventory.objects);
    return {std::move(inventory), std::move(checkpoints)};
}

StoragePrefixPlan StorageQueries::PrefixQueryObjects(const PromptPrefix& prompt, std::span<const ContentHash> hashes,
                                                     std::int32_t floor) const {
    ProfileSpan span{"StorageQueries::PrefixQueryObjects"};
    StoragePrefixPlan out;
    const auto page_size = store_.PrefixGranularity();
    const auto pages = prompt.max_tokens / page_size;
    const auto present = [&](const CacheKey& key) {
        const auto& index = store_.Groups()[key.group_id].Index();
        return index.Contains(store_.DevicePool(), key) ||
               (store_.HostPool() && index.Contains(*store_.HostPool(), key));
    };
    struct HistoryBlock {
        std::int32_t end_tokens;
        std::size_t group;
        std::int32_t offset, per_page;
    };
    // All pages have the same within-page history order. Sort that small
    // geometry once, rather than sorting every request object by position.
    std::vector<HistoryBlock> history;
    std::size_t state_count = 0;
    for (const auto i : store_.MatchOrder()) {
        const auto& group = store_.Groups()[i];
        if (store_.GroupIsState(i)) {
            const auto step = std::lcm<std::int64_t>(page_size, group.Spec().checkpoint_granularity);
            const auto count = static_cast<std::size_t>(prompt.max_tokens / step - floor / step);
            _assert(count <= out.objects.max_size() - state_count, "State inventory exceeds size_t range");
            state_count += count;
            continue;
        }
        const auto grain = store_.Geometry()[i].BlockGranularity();
        const auto per_page = page_size / grain;
        for (std::int32_t offset = 0; offset < per_page; ++offset)
            history.push_back({static_cast<std::int32_t>((std::int64_t{offset} + 1) * grain), i, offset, per_page});
    }
    std::ranges::stable_sort(history, {}, &HistoryBlock::end_tokens);
    for (std::int32_t page = 0; page < pages; ++page) {
        for (const auto& block : history) {
            const auto index = std::int64_t{page} * block.per_page + block.offset;
            _assert(index <= std::numeric_limits<std::int32_t>::max(), "history slot exceeds int32 range");
            const CacheKey key{.group_id = store_.Groups()[block.group].Id(),
                               .content_hash = hashes[page],
                               .page_offset = block.offset};
            // Preserve incidental holes below the complete local boundary.
            if (std::int64_t{page} * page_size + block.end_tokens <= floor && present(key)) continue;
            out.objects.push_back({key, static_cast<std::int32_t>(index)});
        }
    }
    _assert(state_count <= out.objects.max_size() - out.objects.size(), "object inventory exceeds size_t range");
    out.objects.reserve(out.objects.size() + state_count);
    // Keep the existing stable order: history ascending, then State descending
    // by boundary and in MatchOrder within each boundary.
    for (std::int32_t page = pages; page > 0; --page) {
        const auto boundary = static_cast<std::int32_t>(std::int64_t{page} * page_size);
        if (boundary <= floor) break;
        for (const auto i : store_.MatchOrder()) {
            const auto& group = store_.Groups()[i];
            if (!store_.GroupIsState(i) || boundary % group.Spec().checkpoint_granularity != 0) continue;
            out.objects.push_back(
                {CacheKey{.group_id = group.Id(), .content_hash = hashes[page - 1], .page_offset = 0}, kPeerStateSlot});
        }
    }
    out.max_tokens = prompt.max_tokens;
    return out;
}

std::vector<StoragePrefixCheckpoint> StorageQueries::CheckpointQueryIndices(
    const PromptPrefix& prompt, std::span<const ContentHash> hashes, std::int32_t floor,
    std::span<const StoragePrefixObject> inventory) const {
    ProfileSpan span{"StorageQueries::CheckpointQueryIndices"};
    std::vector<StoragePrefixCheckpoint> result;
    // Refer directly to the inventory. A window block absent from the
    // inventory was already available in Device or Host when it was built.
    const auto page_size = store_.PrefixGranularity();
    constexpr auto missing = std::numeric_limits<std::size_t>::max();
    std::vector<std::vector<std::size_t>> window_indices(store_.Groups().size());
    for (const auto i : store_.MatchOrder()) {
        if (!store_.GroupIsState(i) && !store_.Groups()[i].Matcher().IsPrefixClosed())
            window_indices[i].resize(prompt.max_tokens / store_.Geometry()[i].BlockGranularity(), missing);
    }
    // State is already a descending boundary stream. Consume its indices in
    // that order; no hash table or repeated State key construction is needed.
    std::vector<std::size_t> state_indices(store_.NumStateGroups() > 0 ? store_.Groups().size() : 0, missing);
    std::size_t state_cursor = 0;
    for (; state_cursor < inventory.size(); ++state_cursor) {
        const auto& object = inventory[state_cursor];
        const auto group = object.key.group_id;
        if (store_.GroupIsState(group)) break;
        if (!window_indices[group].empty()) window_indices[group][object.slot] = state_cursor;
    }
    for (auto full = prompt.max_tokens; full > floor; full -= page_size) {
        for (const auto i : store_.MatchOrder()) {
            if (!store_.GroupIsState(i)) continue;
            state_indices[i] = missing;
            if (full % store_.Groups()[i].Spec().checkpoint_granularity != 0) continue;
            _assert(state_cursor < inventory.size() && inventory[state_cursor].key.group_id == i &&
                        inventory[state_cursor].key.content_hash == hashes[full / page_size - 1],
                    "State inventory follows descending boundaries and group order");
            state_indices[i] = state_cursor++;
        }
        if (full % store_.CheckpointGranularity() != 0) continue;
        StoragePrefixCheckpoint point{full, {}};
        bool aligned = true;
        for (const auto i : store_.MatchOrder()) {
            const auto& group = store_.Groups()[i];
            if (store_.GroupIsState(i)) {
                if (full % group.Spec().checkpoint_granularity != 0) {
                    aligned = false;
                    break;
                }
                if (state_indices[i] != missing) point.object_indices.push_back(state_indices[i]);
            } else if (!window_indices[i].empty()) {
                const auto grain = store_.Geometry()[i].BlockGranularity();
                const auto window = store_.SlidingWindowBlocks(static_cast<std::int32_t>(i), full);
                const auto sink = store_.SinkBlocksBelow(static_cast<std::int32_t>(i), window);
                const auto add_range = [&](std::int32_t first, std::int32_t end) {
                    for (auto block = first; block < end; ++block) {
                        const auto index = window_indices[i][block];
                        if (index != missing) point.object_indices.push_back(index);
                    }
                };
                add_range(sink.first, std::min(sink.past_end, full / grain));
                add_range(window.first, full / grain);
            }
        }
        if (aligned) result.push_back(std::move(point));
    }
    _assert(state_cursor == inventory.size(), "every State inventory entry belongs to its boundary");
    return result;
}

StoragePrefixPlan StorageQueries::ResumablePrefixObjects(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                         std::span<const std::uint64_t> sizes,
                                                         std::uint64_t max_bytes) const {
    ProfileSpan span{"StorageQueries::ResumablePrefixObjects"};
    if (hits.size() != sizes.size()) throw std::invalid_argument("storage hit cost shape mismatch");
    std::unordered_map<CacheKey, std::uint64_t, CacheKeyHash> bytes;
    bytes.reserve(hits.size());
    for (std::size_t i = 0; i < hits.size(); ++i) bytes.emplace(hits[i], sizes[i]);
    const auto local = prober_.ProbePromptPrefix(prompt);
    const auto floor = std::max(local.device.num_common_tokens, local.host.num_common_tokens);
    std::unordered_set<ContentHash> local_hashes;
    local_hashes.reserve(floor / store_.PrefixGranularity());
    for (const auto& hash : prompt.prefix_hashes.first(floor / store_.PrefixGranularity())) local_hashes.emplace(hash);
    const auto local_source = [&](const CacheKey& key) { return local_hashes.contains(key.content_hash); };
    // The local probe already prepared this prompt's group keys. Reuse its
    // immutable names; availability and costs remain live in this invocation.
    const auto& keys = *local.group_keys;
    const auto contains = [&](const CacheKey& key, CacheTier tier) {
        const auto& index = store_.Groups()[key.group_id].Index();
        if (tier == CacheTier::kDevice) return local_source(key) && index.Contains(store_.DevicePool(), key);
        return bytes.contains(key) ||
               (local_source(key) && store_.HostPool() && index.Contains(*store_.HostPool(), key));
    };
    const auto cost = [&](const CacheKey& key) -> std::uint64_t {
        if (local_source(key) && store_.HostPool() &&
            store_.Groups()[key.group_id].Index().Contains(*store_.HostPool(), key))
            return 0;
        const auto it = bytes.find(key);
        return it == bytes.end() ? 0 : it->second;
    };
    std::vector<std::vector<std::uint64_t>> sums(store_.Groups().size());
    // Summarize holes once. The shared recovery matcher then checks any window
    // interval without rescanning the whole KV prefix for every checkpoint.
    std::vector<std::array<std::vector<std::int32_t>, 2>> missing(store_.Groups().size());
    auto upper = prompt.max_tokens;
    std::vector<std::size_t> state_groups;
    for (const auto group : store_.MatchOrder()) {
        if (store_.GroupIsState(group)) {
            state_groups.push_back(group);
            continue;
        }
        const auto grain = store_.Geometry()[group].BlockGranularity();
        const bool prefix_closed = store_.Groups()[group].Matcher().IsPrefixClosed();
        auto& sizes = sums[group];
        sizes.reserve(static_cast<std::size_t>(upper / grain) + 1);
        sizes.push_back(0);
        for (std::int32_t block = 0; block < upper / grain; ++block) {
            const auto& key = keys[group][block];
            const auto& index = store_.Groups()[group].Index();
            const bool device = local_source(key) && index.Contains(store_.DevicePool(), key);
            const bool local_host = local_source(key) && store_.HostPool() && index.Contains(*store_.HostPool(), key);
            const auto found = bytes.find(key);
            const bool host = local_host || found != bytes.end();
            if (prefix_closed && !device && !host) {
                upper = block * grain;
                break;
            }
            const auto size = local_host || found == bytes.end() ? 0 : found->second;
            if (size > std::numeric_limits<std::uint64_t>::max() - sizes.back())
                throw std::overflow_error("storage prefix cost overflow");
            sizes.push_back(sizes.back() + size);
            if (!device) missing[group][0].push_back(block);
            if (!host) missing[group][1].push_back(block);
        }
    }
    StoragePrefixPlan out;
    const auto page_size = store_.PrefixGranularity();
    for (auto full = upper / page_size * page_size; full > 0; full -= page_size) {
        if (full % store_.CheckpointGranularity() != 0) continue;
        const ContentHash hash{prompt.prefix_hashes[full / page_size - 1]};
        if (std::ranges::any_of(state_groups, [&](std::size_t group) {
                const CacheKey key{.group_id = static_cast<std::uint32_t>(group), .content_hash = hash};
                return !contains(key, CacheTier::kDevice) && !contains(key, CacheTier::kHost);
            }))
            continue;
        const auto route = ResolveRecoveryRanges(
            store_, full, true, true, [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
                if (store_.GroupIsState(group)) {
                    const CacheKey key{.group_id = static_cast<std::uint32_t>(group), .content_hash = hash};
                    return contains(key, tier) ? end : first;
                }
                const auto& holes = missing[group][tier == CacheTier::kDevice ? 0 : 1];
                const auto it = std::lower_bound(holes.begin(), holes.end(), first);
                return it == holes.end() ? end : std::min(*it, end);
            });
        if (!route) continue;
        std::uint64_t required = 0;
        bool fits = true;
        for (const auto& range : route->dependencies) {
            if (range.tier == CacheTier::kDevice) continue;
            const auto amount =
                store_.GroupIsState(range.group)
                    ? cost(CacheKey{.group_id = static_cast<std::uint32_t>(range.group), .content_hash = hash})
                    : sums[range.group][range.past_end] - sums[range.group][range.first];
            if (amount > max_bytes - required) {
                fits = false;
                break;
            }
            required += amount;
        }
        if (!fits) continue;
        out.max_tokens = full;
        for (const auto& range : route->dependencies) {
            if (range.tier == CacheTier::kDevice) continue;
            for (auto block = range.first; block < range.past_end; ++block) {
                const bool state = store_.GroupIsState(range.group);
                const CacheKey key =
                    state ? CacheKey{.group_id = static_cast<std::uint32_t>(range.group), .content_hash = hash}
                          : keys[range.group][block];
                if (local_source(key) && store_.HostPool() &&
                    store_.Groups()[range.group].Index().Contains(*store_.HostPool(), key))
                    continue;
                out.objects.push_back({key, state ? kPeerStateSlot : block});
            }
        }
        break;
    }
    return out;
}

StorageQuery StorageQueries::QueryInventory(const PromptPrefix& prompt) const {
    ProfileSpan span{"StorageQueries::QueryInventory"};
    const auto grain = store_.PrefixGranularity();
    _assert(
        prompt.max_tokens >= 0 && static_cast<std::size_t>(prompt.max_tokens / grain) <= prompt.prefix_hashes.size(),
        "storage query bound exceeds the supplied prefix hashes");
    StorageQuery out;
    out.max_tokens = prompt.max_tokens;
    if (prompt.max_tokens == 0) return out;
    const auto local = prober_.ProbePromptPrefix(prompt);
    const auto floor =
        std::max({local.device.num_common_tokens, local.host.num_common_tokens, prompt.storage_floor_tokens});
    std::vector<ContentHash> hashes;
    std::unordered_map<ContentHash, std::int32_t> boundaries;
    const auto pages = static_cast<std::size_t>(prompt.max_tokens / grain);
    hashes.reserve(pages);
    boundaries.reserve(pages + 1);
    for (std::size_t i = 0; i < pages; ++i) {
        hashes.emplace_back(prompt.prefix_hashes[i]);
        boundaries.emplace(hashes.back(), static_cast<std::int32_t>((static_cast<std::int64_t>(i) + 1) * grain));
    }
    auto aligned = prompt;
    aligned.max_tokens = prompt.max_tokens / grain * grain;
    aligned.tail.reset();
    auto inventory = PrefixQueryObjects(aligned, hashes, floor);
    std::unordered_map<CacheKey, std::uint32_t, CacheKeyHash> indices;
    indices.reserve(prompt.held_host_keys.size() + inventory.objects.size());
    for (const auto& key : prompt.held_host_keys) indices.emplace(key, UINT32_MAX);
    const auto add = [&](const StoragePrefixObject& object) {
        const auto& key = object.key;
        if (host_.ContainsHostCachedBlock(key)) return;
        _assert(out.keys.size() < UINT32_MAX, "query inventory index exceeds uint32");
        if (!indices.try_emplace(key, static_cast<std::uint32_t>(out.keys.size())).second) return;
        const bool state = store_.GroupIsState(key.group_id);
        const auto block_grain = state ? grain : store_.Geometry()[key.group_id].BlockGranularity();
        const auto end = state ? boundaries.at(key.content_hash)
                               : static_cast<std::int32_t>(std::min<std::int64_t>(
                                     prompt.max_tokens, (std::int64_t{object.slot} + 1) * block_grain));
        out.keys.push_back(key);
        out.key_tokens.push_back(state ? std::min(grain, end) : end - object.slot * block_grain);
        out.key_boundaries.push_back(end);
    };
    for (const auto& object : inventory.objects) add(object);
    // Keep the exact-tail contract for backends that publish such checkpoints.
    // Only its additional objects are appended; aligned history is shared.
    if (prompt.max_tokens != aligned.max_tokens && prompt.tail) {
        boundaries.emplace(prompt.tail->hash, prompt.max_tokens);
        const auto tail = SharedPrefixObjects(prompt, std::numeric_limits<std::size_t>::max());
        for (const auto& object : tail.objects) add(object);
    }
    StoragePrefixQuery prefix_query;
    for (std::size_t i = 0; i < out.keys.size(); ++i) {
        _assert(i <= UINT32_MAX, "query inventory index exceeds uint32");
        const auto group = out.keys[i].group_id;
        if (!store_.GroupIsState(group) && store_.Groups()[group].Matcher().IsPrefixClosed())
            prefix_query.history.push_back(
                {out.key_boundaries[i] - out.key_tokens[i], out.key_boundaries[i], static_cast<std::uint32_t>(i)});
    }
    // PrefixQueryObjects emits history in end order; exact-tail history is appended last.
    const auto append_checkpoint = [&](std::int32_t tokens, auto&& objects) {
        StorageCheckpointDependency point{tokens, {}};
        for (const auto& object : objects) {
            const auto group = object.key.group_id;
            if (!store_.GroupIsState(group) && store_.Groups()[group].Matcher().IsPrefixClosed()) continue;
            if (const auto it = indices.find(object.key); it != indices.end() && it->second != UINT32_MAX)
                point.key_indices.push_back(it->second);
        }
        prefix_query.checkpoints.push_back(std::move(point));
    };
    if (prompt.tail && prompt.max_tokens > aligned.max_tokens) {
        const auto exact = SharedPrefixObjects(prompt, std::numeric_limits<std::size_t>::max());
        if (exact.max_tokens > floor) append_checkpoint(exact.max_tokens, exact.objects);
    }
    const auto points = CheckpointQueryIndices(aligned, hashes, floor, inventory.objects);
    for (const auto& point : points) {
        StorageCheckpointDependency checkpoint{point.max_tokens, {}};
        for (const auto index : point.object_indices)
            if (const auto it = indices.find(inventory.objects[index].key);
                it != indices.end() && it->second != UINT32_MAX)
                checkpoint.key_indices.push_back(it->second);
        prefix_query.checkpoints.push_back(std::move(checkpoint));
    }
    out.prefix_query = std::move(prefix_query);
    return out;
}

StorageQuery StorageQueries::MissingStorageKeys(const PromptPrefix& prompt, std::size_t max_keys) const {
    _assert(prompt.max_tokens >= 0 &&
                static_cast<std::size_t>(prompt.max_tokens / store_.PrefixGranularity()) <= prompt.prefix_hashes.size(),
            "storage query bound exceeds the supplied prefix hashes");
    const PrefixProbe local = prober_.ProbePromptPrefix(prompt);
    const std::unordered_set<CacheKey, CacheKeyHash> held(prompt.held_host_keys.begin(), prompt.held_host_keys.end());
    StorageQuery query;
    const auto local_tokens =
        std::max({local.device.num_common_tokens, local.host.num_common_tokens, prompt.storage_floor_tokens});
    const auto floor = std::max(local.device.full_page_tokens, local.host.full_page_tokens);
    query.max_tokens = local_tokens;
    if (max_keys == 0 || prompt.max_tokens <= local_tokens) return query;
    struct Candidate {
        std::int32_t full_tokens;
        std::int32_t tail_tokens;
        ContentHash hash;
    };
    std::vector<Candidate> candidates;
    prober_.ForEachCandidateBoundary(prompt, floor, prompt.max_tokens,
                                     [&](std::int32_t full_tokens, std::int32_t tail_tokens, const ContentHash& hash) {
                                         if (full_tokens + tail_tokens <= local_tokens) return true;
                                         candidates.push_back({full_tokens, tail_tokens, hash});
                                         return true;
                                     });

    // Temporary assumptions let the ordinary matcher enumerate a complete
    // candidate's Full history, SWA window and endpoint State. They never
    // become published hits or acquire any Host references. They cover every
    // page: the Device decides where a candidate's Host suffix starts, and the
    // matcher consults them only from there on.
    std::unordered_set<CacheKey, CacheKeyHash> possible;
    for (const std::size_t i : store_.MatchOrder()) {
        const auto per_prefix = store_.BlocksPerBoundary(static_cast<std::int32_t>(i));
        const auto end = static_cast<std::size_t>(prompt.max_tokens / store_.PrefixGranularity() * per_prefix);
        for (std::size_t j = 0; j < end; ++j) possible.insert((*local.group_keys)[i][j]);
        for (const auto& candidate : candidates) {
            if (candidate.tail_tokens > 0) {
                for (const auto& key : store_.TailKeysForGroup(i, candidate.hash, candidate.tail_tokens))
                    possible.insert(key);
            }
        }
    }

    // Each candidate above the local hit resumes at the Device's KV prefix
    // plus a Host suffix: only the suffix's keys missing from Host are asked
    // for, never a Device-resident checkpoint or KV page below the split.
    std::unordered_set<CacheKey, CacheKeyHash> selected;
    for (const auto& boundary : candidates) {
        auto candidate = prompt;
        candidate.max_tokens = boundary.full_tokens + boundary.tail_tokens;
        candidate.tail =
            boundary.tail_tokens > 0
                ? std::optional{TailPublication{.tail_tokens = boundary.tail_tokens, .hash = boundary.hash}}
                : std::nullopt;
        const auto suffix = prober_.ProbeHostSuffix(candidate, *local.group_keys, store_.MatchOrder(), local_tokens,
                                                    &possible, local.device);
        const PrefixProbe::Tier& probe = suffix.host;
        _assert(probe.num_common_tokens == candidate.max_tokens, "an optimistic candidate must match completely");
        std::vector<CacheKey> additional;
        std::vector<std::int32_t> additional_tokens;
        std::vector<std::int32_t> additional_boundaries;
        std::unordered_set<CacheKey, CacheKeyHash> distinct;
        bool fits = true;
        forEachStorageDependency(
            probe, *local.group_keys, suffix.device.full_page_tokens,
            [&](const CacheKey& key, std::int32_t logical_block) {
                if (!fits || host_.ContainsHostCachedBlock(key) || held.contains(key) || selected.contains(key) ||
                    !distinct.insert(key).second)
                    return;
                if (additional.size() == max_keys - query.keys.size()) {
                    fits = false;
                    return;
                }
                additional.push_back(key);
                const auto grain = store_.GroupIsState(key.group_id)
                                       ? store_.PrefixGranularity()
                                       : store_.Geometry()[key.group_id].BlockGranularity();
                additional_tokens.push_back(std::min(grain, candidate.max_tokens - logical_block * grain));
                additional_boundaries.push_back(
                    store_.Groups()[key.group_id].Matcher().IsPrefixClosed()
                        ? static_cast<std::int32_t>(
                              std::min<std::int64_t>(candidate.max_tokens, (std::int64_t{logical_block} + 1) * grain))
                        : candidate.max_tokens);
            });
        if (!fits) continue;
        query.max_tokens = std::max(query.max_tokens, candidate.max_tokens);
        selected.insert(additional.begin(), additional.end());
        query.keys.insert(query.keys.end(), additional.begin(), additional.end());
        query.key_tokens.insert(query.key_tokens.end(), additional_tokens.begin(), additional_tokens.end());
        query.key_boundaries.insert(query.key_boundaries.end(), additional_boundaries.begin(),
                                    additional_boundaries.end());
        if (query.keys.size() == max_keys) break;
    }
    return query;
}

std::optional<StorageQueryProgress> StorageQueries::EarlierQueryWindow(const PromptPrefix& prompt,
                                                                       const StorageQueryProgress& progress,
                                                                       std::size_t max_keys) const {
    auto bound = progress.inventory.max_tokens - 1;
    auto oldest_state = progress.inventory.max_tokens;
    bool missing = false, has_state = false;
    for (std::size_t i = 0; i < progress.inventory.keys.size(); ++i) {
        const auto& key = progress.inventory.keys[i];
        if (store_.GroupIsState(key.group_id)) {
            has_state = true;
            oldest_state = std::min(oldest_state, progress.inventory.key_boundaries[i]);
        }
        if (progress.results[i] != StorageQueryProgress::Result::Miss) continue;
        missing = true;
        if (store_.Groups()[key.group_id].Matcher().IsPrefixClosed() && !host_.ContainsHostCachedBlock(key))
            bound = std::min(bound, progress.inventory.key_boundaries[i] - progress.inventory.key_tokens[i]);
    }
    if (has_state) bound = std::min(bound, oldest_state - 1);
    if (!missing || bound <= prompt.storage_floor_tokens) return std::nullopt;
    auto earlier = prompt;
    earlier.max_tokens = std::min(bound, prompt.max_tokens);
    earlier.tail.reset();
    auto query = MissingStorageKeys(earlier, max_keys);
    if (query.keys.empty() || query.max_tokens >= progress.inventory.max_tokens) return std::nullopt;
    StorageQueryProgress next{std::move(query)};
    for (std::size_t i = 0; i < next.inventory.keys.size(); ++i)
        if (const auto found = progress.by_key.find(next.inventory.keys[i]); found != progress.by_key.end())
            next.results[i] = progress.results[found->second];
    return next;
}

StorageQueryBatch StorageQueries::NextQueryBatch(const PromptPrefix& prompt, StorageQueryProgress& progress,
                                                 std::size_t max_keys) const {
    _assert(progress.pending.empty(), "The previous query must retire before another batch is planned");
    StorageQueryBatch out;
    if (max_keys == 0) return out;
    const std::unordered_set<CacheKey, CacheKeyHash> held(prompt.held_host_keys.begin(), prompt.held_host_keys.end());
    auto possible = held;
    for (std::size_t i = 0; i < progress.inventory.keys.size(); ++i) {
        if (progress.results[i] != StorageQueryProgress::Result::Miss) possible.insert(progress.inventory.keys[i]);
    }
    auto bounded = prompt;
    bounded.max_tokens = std::min(prompt.max_tokens, progress.inventory.max_tokens);
    if (bounded.max_tokens != prompt.max_tokens) bounded.tail.reset();
    const auto keys = prober_.ResolvePreparedPrefixKeys(bounded);
    const auto device = prober_.ProbeTier(bounded, *keys, store_.MatchOrder(), /*claim_partial=*/true);
    const auto suffix =
        prober_.ProbeHostSuffix(bounded, *keys, store_.MatchOrder(), device.num_common_tokens, &possible, device);
    const auto fallback = [&]() {
        if (auto next = EarlierQueryWindow(prompt, progress, max_keys)) {
            progress = std::move(*next);
            return NextQueryBatch(prompt, progress, max_keys);
        }
        return out;
    };
    out.query.max_tokens = suffix.host.num_common_tokens;
    if (suffix.host.num_common_tokens <= std::max(device.num_common_tokens, prompt.storage_floor_tokens))
        return fallback();

    struct History {
        std::size_t position;
        std::int64_t end_tokens;
    };
    std::vector<History> history;
    std::vector<std::size_t> other;
    forEachStorageDependency(
        suffix.host, *keys, suffix.device.full_page_tokens, [&](const CacheKey& key, std::int32_t block) {
            if (host_.ContainsHostCachedBlock(key) || held.contains(key)) return;
            const auto found = progress.by_key.find(key);
            _assert(found != progress.by_key.end(), "An optimistic remote dependency belongs to the query inventory");
            const auto index = found->second;
            if (store_.Groups()[key.group_id].Matcher().IsPrefixClosed()) {
                if (progress.results[index] == StorageQueryProgress::Result::Unknown)
                    history.push_back(
                        {index, (std::int64_t{block} + 1) * store_.Geometry()[key.group_id].BlockGranularity()});
            } else if (progress.results[index] == StorageQueryProgress::Result::Unknown) {
                other.push_back(index);
            }
        });
    const auto add = [&](std::size_t index) {
        if (out.positions.size() == max_keys) return;
        out.positions.push_back(index);
        out.query.keys.push_back(progress.inventory.keys[index]);
        out.query.key_tokens.push_back(progress.inventory.key_tokens[index]);
        out.query.key_boundaries.push_back(progress.inventory.key_boundaries[index]);
    };
    // Fill the caller's bounded batch with history and endpoint dependencies.
    // Separate first-page and State probes add scheduler turns and network
    // round trips even when the complete dependency set fits one operation.
    std::ranges::stable_sort(history, {}, &History::end_tokens);
    for (const auto& item : history) {
        if (out.positions.size() == max_keys) break;
        add(item.position);
    }
    for (const auto index : other) add(index);
    // After a State miss, batch lower checkpoints of the failed group. Other
    // groups are still mandatory in the native match, not inferred present.
    std::unordered_set<std::uint32_t> missing_state_groups;
    for (std::size_t i = 0; i < progress.results.size(); ++i)
        if (progress.results[i] == StorageQueryProgress::Result::Miss &&
            store_.GroupIsState(progress.inventory.keys[i].group_id))
            missing_state_groups.insert(progress.inventory.keys[i].group_id);
    if (!other.empty() && !missing_state_groups.empty()) {
        const std::unordered_set<std::size_t> required(other.begin(), other.end());
        for (std::size_t i = 0; i < progress.results.size(); ++i)
            if (progress.results[i] == StorageQueryProgress::Result::Unknown && !required.contains(i) &&
                missing_state_groups.contains(progress.inventory.keys[i].group_id) &&
                progress.inventory.key_boundaries[i] <= suffix.host.num_common_tokens)
                add(i);
    }
    if (out.positions.empty()) {
        const auto local = prober_.ProbePromptPrefix(bounded);
        if (suffix.host.num_common_tokens <= std::max(local.device.num_common_tokens, local.host.num_common_tokens))
            return fallback();
    }
    return out;
}

StorageReservation StorageQueries::ReserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t max_blocks) {
    return reserveStoragePrefix(prompt, hits, max_blocks, max_blocks, nullptr, nullptr, nullptr);
}

StorageReservation StorageQueries::ReserveStoragePrefixWithRetry(const PromptPrefix& prompt,
                                                                 std::span<const CacheKey> hits, std::size_t available,
                                                                 std::size_t limit, bool& retry) {
    retry = false;
    return reserveStoragePrefix(prompt, hits, available, limit, nullptr, &retry, nullptr);
}

StorageReservation StorageQueries::ReserveExactStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                             std::size_t available, std::size_t limit, bool& retry) {
    retry = false;
    return reserveStoragePrefix(prompt, hits, available, limit, &retry, nullptr, nullptr);
}

StorageReservation StorageQueries::ReserveDiskPrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                     std::size_t max_blocks) {
    FatalCheck(store_.DiskPool() != nullptr, "Disk prefix reservation requires a Disk pool");
    return reserveStoragePrefix(prompt, hits, max_blocks, max_blocks, nullptr, nullptr, store_.DiskPool());
}

StorageReservation StorageQueries::reserveStoragePrefix(const PromptPrefix& prompt, std::span<const CacheKey> hits,
                                                        std::size_t max_blocks, std::size_t limit, bool* exact_retry,
                                                        bool* credit_retry, const BlockPool* source_pool) {
    const std::unordered_set<CacheKey, CacheKeyHash> held(prompt.held_host_keys.begin(), prompt.held_host_keys.end());
    std::unordered_set<CacheKey, CacheKeyHash> remote(hits.begin(), hits.end());
    remote.insert(prompt.held_host_keys.begin(), prompt.held_host_keys.end());
    // The Device-only probe: the reservation matches the Host suffix (Host and
    // remote) above its boundary again, under the same Host-suffix rule as
    // admission.
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    auto candidate = prompt;
    StorageReservation result;
    std::vector<CacheBlockRef> warm_blocks;
    std::vector<std::uint32_t> groups;
    std::vector<std::int32_t> buckets;
    while (candidate.max_tokens > std::max(device_only.num_common_tokens, prompt.storage_floor_tokens)) {
        // Release rejected candidates' warm pins before the next probe.
        warm_blocks.clear();
        groups.clear();
        buckets.clear();
        result.keys.clear();
        result.logical_blocks.clear();
        result.blocks.clear();
        result.sources.clear();
        result.tail.reset();
        result.tail_prior = ContentHash{};
        const auto suffix = prober_.ProbeHostSuffix(candidate, group_keys, store_.MatchOrder(),
                                                    device_only.num_common_tokens, &remote, device_only);
        const PrefixProbe::Tier& probe = suffix.host;
        if (probe.num_common_tokens <= device_only.num_common_tokens ||
            (exact_retry && probe.num_common_tokens != prompt.max_tokens))
            return {};
        bool missing_source = false;
        const auto pin = [&](const CacheKey& key, std::int32_t logical_block) {
            if (missing_source) return;
            if (held.contains(key)) return;
            auto ref = store_.AcquireHostCachedBlock(key);
            if (ref) {
                warm_blocks.push_back(std::move(ref));
            } else {
                std::int32_t bucket = logical_block % store_.Groups()[key.group_id].Spec().shard_count;
                if (source_pool != nullptr) {
                    auto source = store_.Groups()[key.group_id].Index().Find(*source_pool, key);
                    if (!source) {
                        missing_source = true;
                        return;
                    }
                    bucket = store_.Groups()[key.group_id].Allocator().BucketOf(source->Location());
                    result.sources.push_back(std::move(source));
                }
                result.keys.push_back(key);
                result.logical_blocks.push_back(logical_block);
                groups.push_back(key.group_id);
                buckets.push_back(bucket);
            }
        };
        // Protect warm dependencies only while allocating destinations. They
        // stay evictable during I/O; ordinary admission matches the cache again.
        forEachStorageDependency(probe, group_keys, suffix.device.full_page_tokens, pin);
        if (missing_source) return {};
        if (probe.tail) {
            result.tail_prior =
                probe.full_page_tokens == 0
                    ? ContentHash{}
                    : ContentHash{prompt.prefix_hashes[probe.full_page_tokens / store_.PrefixGranularity() - 1]};
            result.tail = TailPublication{.tail_tokens = probe.tail->tail_tokens, .hash = probe.tail->hash};
        }
        if (result.keys.empty()) return {};
        const auto needed = result.keys.size() + warm_blocks.size();
        // These credits are already held by healthy storage work. Keeping a
        // confirmed checkpoint avoids turning a temporary shortage into compute.
        if (credit_retry && needed > max_blocks && needed <= limit) {
            *credit_retry = true;
            return {};
        }
        if (exact_retry && needed > limit) return {};
        if (needed <= max_blocks) {
            auto allocation = host_.AcquireHostLanding(groups, buckets);
            if (allocation.stats.allocated == groups.size()) {
                result.num_tokens = probe.num_common_tokens;
                result.blocks = std::move(allocation.blocks);
                return result;
            }
        }
        if (exact_retry) {
            *exact_retry = true;
            return {};
        }
        // Re-run the matcher; a window/state mask cannot be truncated safely.
        candidate.max_tokens = probe.num_common_tokens - 1;
        candidate.tail.reset();
    }
    return {};
}

std::int32_t StorageQueries::ResumableStorageTokens(const PromptPrefix& prompt, std::span<const CacheKey> hits) const {
    if (hits.empty() || prompt.max_tokens <= 0) return 0;
    std::unordered_set<CacheKey, CacheKeyHash> remote(hits.begin(), hits.end());
    remote.insert(prompt.held_host_keys.begin(), prompt.held_host_keys.end());
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    const auto suffix = prober_.ProbeHostSuffix(prompt, group_keys, store_.MatchOrder(), device_only.num_common_tokens,
                                                &remote, device_only);
    return std::max(device_only.num_common_tokens, suffix.host.num_common_tokens);
}

PrefixProber::PrefixListing StorageQueries::ListWithDisk(const PromptPrefix& prompt,
                                                         std::span<const CacheKey> disk_hits) const {
    const BlockPool* disk_pool = store_.DiskPool();
    if (disk_pool == nullptr || disk_hits.empty()) return {};
    const std::unordered_set<CacheKey, CacheKeyHash> disk(disk_hits.begin(), disk_hits.end());
    const PreparedPrefixKeys keys = prober_.ResolvePreparedPrefixKeys(prompt);
    const auto& group_keys = *keys;
    const PrefixProbe::Tier device_only =
        prober_.ProbeTier(prompt, group_keys, store_.MatchOrder(), /*claim_partial=*/true);
    // The Disk's keys stand in as Host hits, as for a Disk prefetch.
    const auto suffix = prober_.ProbeHostSuffix(prompt, group_keys, store_.MatchOrder(), device_only.num_common_tokens,
                                                &disk, device_only);
    if (suffix.host.num_common_tokens <= device_only.num_common_tokens) return {};
    PrefixProber::PrefixListing out{.num_tokens = suffix.host.num_common_tokens};
    bool missing = false;
    const auto list = [&](const CacheKey& key, std::int32_t logical_block, bool device_part) {
        const auto& group = store_.Groups()[key.group_id];
        const bool state = store_.GroupIsState(key.group_id);
        // A State group's one checkpoint, the Device's first.
        if (state && std::ranges::any_of(out.pages, [&](const PrefixProber::ListedPage& page) {
                return page.key.group_id == key.group_id;
            })) {
            return;
        }
        std::array<std::pair<const BlockPool*, CacheTier>, 3> tiers{
            std::pair{&store_.DevicePool(), CacheTier::kDevice},
            std::pair{store_.HostPool(), CacheTier::kHost},
            std::pair{disk_pool, CacheTier::kDisk},
        };
        for (const auto& [pool, tier] : tiers) {
            if (pool == nullptr || (device_part && tier != CacheTier::kDevice)) continue;
            if (const auto location = group.Index().LocationOf(*pool, key)) {
                out.pages.push_back(PrefixProber::ListedPage{
                    .key = key,
                    .slot = state ? kPeerStateSlot : logical_block,
                    .tier = tier,
                    .block_id = pool->ResolveCacheBlockId(group.Id(), *location),
                });
                return;
            }
        }
        missing = true;
    };
    // ProbeHostSuffix overwrites suffix.device whenever a longer Host/Disk
    // suffix exists; even when split_tokens == 0 (all KV pages live on Disk),
    // suffix.device.per_group can still hold a Device-resident State checkpoint
    // or Device tail (while pure-KV groups have empty hits when split == 0).
    if (!suffix.device.per_group.empty()) {
        forEachStorageDependency(suffix.device, group_keys, /*floor_tokens=*/0,
                                 [&](const CacheKey& key, std::int32_t block) { list(key, block, true); });
    }
    forEachStorageDependency(suffix.host, group_keys, suffix.device.full_page_tokens,
                             [&](const CacheKey& key, std::int32_t block) { list(key, block, false); });
    // A match is read off the indexes it found the keys in.
    _assert(!missing, "a listed key is on no tier");
    return out;
}

}  // namespace tokenspeed
