#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace aila {

// Per-sequence only. Never carry costs or source text between unrelated requests.
struct Q35DraftPolicy {
    double window_ms = 0, plain_ms = 0, yield = 0;
    int windows = 0, plain_left = 0, probes = 0, copy_cooldown = 0;
    std::vector<int32_t> history;

    void reset() {
        window_ms = plain_ms = yield = 0;
        windows = plain_left = probes = copy_cooldown = 0;
        history.clear();
    }

    void remember(int pos, const int32_t* tokens, int count) {
        // Missing history (e.g. imported KV) must not join stale text to a new suffix.
        if (pos != static_cast<int>(history.size())) history.clear();
        if (pos == static_cast<int>(history.size()) && count > 0)
            history.insert(history.end(), tokens, tokens + count);
    }

    // Match an exact suffix including the pending anchor, longest then most
    // recent. Only use an already committed continuation, not overlapping guesses.
    bool copy(int32_t anchor, int width, std::vector<int32_t>& proposal) const {
        const int n = static_cast<int>(history.size());
        if (copy_cooldown || width < 1 || n < width + 6) return false;
        int best = 0, from = -1;
        const int lower = std::max(5, n - 8192);
        for (int i = n - width - 1; i >= lower; --i) {
            if (history[i] != anchor) continue;
            int matched = 0;
            while (matched < 31 && matched < i && history[i - matched - 1] == history[n - matched - 1])
                ++matched;
            if (matched >= 5 && matched > best) {
                best = matched;
                from = i + 1;
                if (matched == 31) break;
            }
        }
        if (from < 0) return false;
        proposal.assign(history.begin() + from, history.begin() + from + width);
        return true;
    }

    bool use_plain() const { return plain_left > 0; }
    void plain(double ms) {
        plain_ms = plain_ms > 0 ? 0.8 * plain_ms + 0.2 * ms : ms;
        if (plain_left) --plain_left;
    }
    void window(double ms, int emitted, int width) {
        // Use ratio of totals, not the mean of per-window rates. A cold
        // first dispatch must not pin the rest of a request in plain mode.
        const double weight = windows == 0 ? 1.0 : (windows < 4 ? 1.0 / (windows + 1) : 0.35);
        window_ms += weight * (ms - window_ms);
        yield += weight * (emitted - yield);
        if (++windows < 3) return;
        if (!plain_ms) {
            if (yield < width * 0.46) plain_left = 3;
            return;
        }
        if (window_ms > 1.08 * plain_ms * yield) {
            plain_left = 8 << std::min(probes, 2);
            ++probes;
        } else if (window_ms < 0.95 * plain_ms * yield) {
            probes = 0;
        }
    }
};

} // namespace aila
