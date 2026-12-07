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

#pragma once

#include <optional>
#include <utility>

#include "fsm/base_event.h"
#include "fsm/storage_states.h"

namespace tokenspeed::fsm {

struct StartPrefetchEvent : InvalidTransitionHandler<StartPrefetchEvent> {
    using InvalidTransitionHandler<StartPrefetchEvent>::operator();

    StartPrefetchEvent(StorageLease lease, std::int64_t deadline_us, std::vector<std::string> hashes,
                       std::int32_t max_tokens, std::optional<TailPublication> tail,
                       std::optional<StorageQueryProgress> query_progress)
        : lease_{std::move(lease)},
          deadline_us_{deadline_us},
          hashes_{std::move(hashes)},
          max_tokens_{max_tokens},
          tail_{std::move(tail)},
          query_progress_{std::move(query_progress)} {}

    Prefetching operator()(Submitted&& state) { return start(std::move(state)); }
    Prefetching operator()(Bootstrapping&& state) { return start(std::move(state)); }

private:
    template <typename State>
    Prefetching start(State&& state) {
        state.admission.storage_prepared = true;
        return Prefetching{std::move(state), std::move(lease_),         deadline_us_, std::move(hashes_), max_tokens_,
                           std::move(tail_), std::move(query_progress_)};
    }
    StorageLease lease_;
    std::int64_t deadline_us_;
    std::vector<std::string> hashes_;
    std::int32_t max_tokens_;
    std::optional<TailPublication> tail_;
    std::optional<StorageQueryProgress> query_progress_;
};

// Ends the L3 wait. With a deadline the completed GET's lease moves to the
// admission resources as the Ready hold, expiring then; without one it dies
// with the state and the request gives the operation up.
struct FinishPrefetchEvent : InvalidTransitionHandler<FinishPrefetchEvent> {
    using InvalidTransitionHandler<FinishPrefetchEvent>::operator();
    explicit FinishPrefetchEvent(std::optional<std::int64_t> ready_deadline_us)
        : ready_deadline_us_{ready_deadline_us} {}

    Prefetching::Continuation operator()(Prefetching&& state) {
        if (ready_deadline_us_) {
            // A longer storage restore extends a completed Peer Host prefix.
            // Keep that prefix pinned both for admission and for read failure.
            if (state.Admission().storage_hold) {
                _assert(!state.Admission().storage_base_hold, "a storage restore has one pinned base");
                state.Admission().storage_base_hold = std::move(state.Admission().storage_hold);
            }
            state.Admission().storage_hold =
                StorageReadyHold{.lease = std::move(state.lease), .deadline_us = *ready_deadline_us_};
        }
        return std::move(state.continuation);
    }

private:
    std::optional<std::int64_t> ready_deadline_us_;
};

}  // namespace tokenspeed::fsm
