// tests/program/prompt_parts_test.cpp - where a prompt read from token 0 places the chain's root (header-only, CPU).
#include "program/serve/prompt_parts.hpp"

#include "basalt/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::serve::root_boundary;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
constexpr int64_t kTurn = 9, kSystem = 1, kUser = 2, kReply = 3, kText = 5;
// a turn: the turn token, its role, `len` tokens of text
void turn(std::vector<int64_t>& ids, int64_t role, int len) {
    ids.push_back(kTurn);
    ids.push_back(role);
    ids.insert(ids.end(), (size_t) len, kText);
}
}  // namespace

int main() {
    // Qwen: the turn token opens every turn, the reply's too
    std::vector<int64_t> chat;
    turn(chat, kSystem, 3000);
    const int64_t user_at = (int64_t) chat.size();
    turn(chat, kUser, 500);
    const int64_t reply_at = (int64_t) chat.size();
    turn(chat, kReply, 4);
    const int64_t n = (int64_t) chat.size();
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read from the last token");
    check(root_boundary(chat, reply_at, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read to the reply header");
    check(root_boundary(chat, n - 1, kTurn, kReply, 4096) == -1, "a system prompt shorter than the minimum: no root");

    // Qwen4: a short reasoning-effort system turn before the client's own system prompt
    std::vector<int64_t> effort;
    turn(effort, kSystem, 12);
    turn(effort, kSystem, 3000);
    const int64_t effort_user_at = (int64_t) effort.size();
    turn(effort, kUser, 500);
    turn(effort, kReply, 4);
    const int64_t en = (int64_t) effort.size();
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048) == -1,
          "leading system turns, no system role known: the first boundary is too early, no root");
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048, kSystem) == effort_user_at,
          "leading system turns: the root at the end of the last of them");
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048, kSystem) == user_at,
          "one system turn with the system role known: the root at its end as before");
    check(root_boundary(chat, n - 1, kTurn, kReply, 0) == -1, "a minimum of 0: never a root");

    std::vector<int64_t> lone;   // a user turn and the reply's header, no system turn
    turn(lone, kUser, 5000);
    turn(lone, kReply, 4);
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, kReply, 2048) == -1,
          "no system turn: the reply's header is no root");
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, -1, 2048) == 5002,
          "a template whose turn token opens no reply: the first boundary is the root");

    // DeepSeek: the turn token opens the user's turn only, so a first chat's root is the system prompt's end
    std::vector<int64_t> ds(3000, kText);
    ds.push_back(kTurn);
    ds.insert(ds.end(), 400, kText);
    ds.push_back(kReply);
    check(root_boundary(ds, (int64_t) ds.size() - 1, kTurn, -1, 2048) == 3000, "a user-turn token: the root at the system prompt's end");

    // Batch-slot checkpoint admission: an in_slot admission leaves live at n - 1 (no decode step yet), which equals
    // the turn checkpoint taken at n - 1; the slot must keep that checkpoint so a later thinking-budget wrap-up matches.
    struct FakeCk {
        std::vector<int32_t> ids;
        std::vector<int32_t> imgs;
    };
    auto eq = [](const int32_t* a, size_t n_ids, const int32_t* b) {
        return std::equal(a, a + n_ids, b);
    };
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {
            {{1, 2}, {}},
            {{1, 2, 3, 4, 5}, {}},        // turn checkpoint at live.size() == n - 1
            {{1, 2, 3, 4, 5, 6}, {}},     // longer than live: ignored
            {{1, 9, 3}, {}},              // different branch: ignored
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 2 && kept[0].ids.size() == 2 && kept[1].ids.size() == 5,
              "in_slot admission keeps both root and turn checkpoint at live.size()");
        check(checks.size() == 2 && checks[0].ids.size() == 6 && checks[1].ids.size() == 3,
              "the kept checkpoints leave the chain (moved, not copied); the others stay in order");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {{{1, 2, 3, 4, 5}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 1 && kept[0].ids.size() == 5,
              "single turn checkpoint at live.size() is kept once without root duplication");
        check(checks.empty(), "a lone kept checkpoint leaves the chain once");
    }
    {
        // the root and the two latest turn ends: a turn after a side request (a guess at the next message, sent with
        // the chat so far) resumes from the turn end before the side request's
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6};
        std::vector<FakeCk> checks = {
            {{1, 2}, {}},              // the root
            {{1, 2, 3}, {}},           // an older turn end
            {{1, 2, 3, 4}, {}},        // the turn end before the side request's
            {{1, 2, 3, 4, 5}, {}},     // the side request's turn end
            {{1, 9}, {}},              // another branch
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 3 && kept[0].ids.size() == 2 && kept[1].ids.size() == 4 && kept[2].ids.size() == 5,
              "a slot keeps its root and its two latest turn ends, shortest first");
        check(checks.size() == 2 && checks[0].ids.size() == 3 && checks[1].ids == std::vector<int32_t>({1, 9}),
              "the older turn end and the other branch stay in the chain, in order");
    }
    {
        // a chain whose root is not first: the slot still takes it first
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {{{1, 2, 3}, {}}, {{1, 2}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 3 && kept[0].ids.size() == 2 && kept[1].ids.size() == 3 && kept[2].ids.size() == 4 &&
                  checks.empty(),
              "the kept checkpoints leave the chain shortest first, whatever their order in it");
    }
    {
        std::vector<FakeCk> dst = {{{1, 2}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> src = {{{1, 2}, {}}, {{1, 2, 3, 4}, {7}}, {{1, 2, 3, 4, 5}, {}}};
        basalt::program::serve::merge_slot_checkpoints(src, dst, eq);
        check(src.empty() && dst.size() == 4 && dst[2].imgs == std::vector<int32_t>{7} && dst[3].ids.size() == 5,
              "merging idle slot 0 checkpoints back skips exact duplicates and preserves distinct checkpoints");
    }
    {
        // slot 0's root back from its slot: first in the chain again, ahead of the turn ends its admission left there
        std::vector<FakeCk> dst = {{{1, 2, 3}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> src = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {}}};
        basalt::program::serve::merge_slot_checkpoints(src, dst, eq);
        check(dst.size() == 4 && dst[0].ids.size() == 2 && dst[1].ids.size() == 3 && dst[2].ids.size() == 4 &&
                  dst[3].ids.size() == 5,
              "merging slot 0's checkpoints back keeps the chain shortest first: its root first");
    }
    {
        // slot 0's turns as the serve loop runs them: each request merges the slot's checkpoints back into the solo
        // chain and checkpoints its turn end there (past --prompt-cache the evictor drops one, pinning the chain's
        // first), and its admission moves the slot's share out again.  No turn mounts the root, so its stamp is the
        // stalest of all: it outlives the turns only where the evictor pins it.
        struct StampedCk {
            std::vector<int32_t> ids;
            std::vector<int32_t> imgs;
            uint64_t used;
        };
        std::vector<StampedCk> chain, slot;
        uint64_t clock = 0;
        const int64_t cap = 6;   // --prompt-cache's default
        std::vector<int32_t> live(100, 1);   // the system prompt
        chain.push_back({live, {}, ++clock});
        bool root_kept = true;
        for (int32_t t = 0; t < 12; ++t) {
            basalt::program::serve::merge_slot_checkpoints(slot, chain, eq);
            live.insert(live.end(), 10, 2 + t);   // the turn
            chain.push_back({live, {}, ++clock});
            while ((int64_t) chain.size() > cap) {
                std::vector<uint64_t> stamps;
                for (const StampedCk& c : chain) stamps.push_back(c.used);
                chain.erase(chain.begin() + (std::ptrdiff_t) eviction_victim(stamps.data(), stamps.size(), cap));
            }
            basalt::program::serve::select_slot_checkpoints(chain, live, eq, slot);
            root_kept = root_kept && !slot.empty() && slot.front().ids.size() == 100;
        }
        check(root_kept, "slot 0's root outlives any number of turns: merged back first, it stays pinned");
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
