// tests/program/grammar_guard_test.cpp - the pack vocabulary reader and the per-request window check (CPU only).
#include "tool_form_fixture.hpp"
#include "basalt/program/grammar/guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program::grammar;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// ids: 0 { 1 } 2 "a" 3 : 4 1 5 True 6 <think> 7 </think> 8 <|im_end|> 9 " x" 10 "\n" 11 <tool_call> 12 hello
static const char* kVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"True\": 5, \"<think>\": 6, \"</think>\": 7, "
    "\"<|im_end|>\": 8, \"\xC4\xA0x\": 9, \"\xC4\x8A\": 10, \"<tool_call>\": 11, \"hello\": 12}";
static const char* kTypes = "[1, 1, 1, 1, 1, 1, 4, 4, 3, 1, 1, 4, 1]";
static const char* kTools =
    R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
    R"("properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}],"tool_choice":"auto"})";

// a reply of blocks: ids 0 { 1 } 2 "a" 3 : 4 1 5 <|message_model|> 6 <|content_thinking|>
// 7 <|content_text|> 8 <|end_message|> 9 <|content_model_end_sampling|> 10 hello 11 <think>
static const char* kBlockVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"<|message_model|>\": 5, \"<|content_thinking|>\": 6, "
    "\"<|content_text|>\": 7, \"<|end_message|>\": 8, \"<|content_model_end_sampling|>\": 9, \"hello\": 10, \"<think>\": 11}";
static const char* kBlockTypes = "[1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 1, 4]";

static PackVocab load_blocks() {
    ReplyForm f;
    f.header = "<|message_model|>";
    f.think_open = "<|content_thinking|>";
    f.think_close = "<|end_message|>";
    f.answer_open = "<|content_text|>";
    set_reply_form(f);
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kBlockVocab, kBlockTypes, 12, {9}, pv, err));
    set_reply_form(ReplyForm());
    return pv;
}

static PackVocab load() {
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kVocab, kTypes, 14, {8}, pv, err));
    return pv;
}

// the refused row's draws: `tokens` are returned in turn (the last repeats); the masks they were drawn under are kept
struct Draws {
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> masks;
    std::vector<float> logits;
    bool fail = false;
    DrawFn draw() {
        return [this](const std::vector<float>& bias, int32_t& t) {
            masks.push_back(bias);
            t = tokens[std::min(masks.size(), tokens.size()) - 1];
            return !fail;
        };
    }
    LogitsFn read() {
        return [this](std::vector<float>& lg) { lg = logits; return true; };
    }
};

int main() {
    set_test_tool_form();
    const PackVocab pv = load();
    CHECK(pv.vocab->bytes(0) == "{");
    CHECK(pv.vocab->bytes(2) == "\"a\"");
    CHECK(pv.vocab->bytes(9) == " x");
    CHECK(pv.vocab->bytes(10) == "\n");
    CHECK(pv.vocab->bytes(8).empty());
    CHECK(pv.vocab->bytes(11) == "<tool_call>");
    CHECK(pv.vocab->bytes(13).empty());
    CHECK(pv.think_open == 6 && pv.think_close == 7);
    {
        PackVocab bad;
        std::string err;
        CHECK(!vocab_from_pack("[1]", kTypes, 14, {}, bad, err));
        CHECK(!vocab_from_pack(kVocab, "{}", 14, {}, bad, err));
    }

    const std::string jo = R"({"kind":"json_object"})";
    std::string err;
    {   // a valid object passes; a refused row is reported and its mask allows the object's opener only
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err) && g.on());
        const int32_t good[] = {0, 2, 3, 4, 1};
        CHECK(g.scan(good, 5, 0) == -1);
    }
    {
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = 5.0f;
        Draws d{{0}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d.masks.size() == 1 && d.masks[0].size() == pv.vocab->size());
        CHECK(d.masks[0][0] == 5.0f && std::isinf(d.masks[0][12]) && std::isinf(d.masks[0][8]));
        const int32_t rest[] = {2, 3, 4, 1};
        CHECK(g.scan(rest, 4, 0) == -1);
        CHECK(g.misses() == 1 && g.on());
    }
    {   // an end token only where the object is complete
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t early[] = {0, 8};
        CHECK(g.scan(early, 2, 0) == 1);
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t done[] = {0, 1, 8};
        CHECK(h.scan(done, 3, 0) == -1);
    }
    {   // a prompt that ends inside a thinking block: free text until the block closes
        Guard g(pv);
        const int64_t prompt[] = {9, 10, 6, 10};
        CHECK(g.begin(jo, prompt, 4, err));
        const int32_t out[] = {12, 12, 7, 0, 1};
        CHECK(g.scan(out, 5, 0) == -1);
        Guard h(pv);
        const int64_t closed[] = {6, 10, 7, 10};
        CHECK(h.begin(jo, closed, 4, err));
        const int32_t first[] = {12};
        CHECK(h.scan(first, 1, 0) == 0);
    }
    {   // tools: free text passes, the opener starts the grammar, then the layout is enforced
        Guard g(pv);
        CHECK(g.begin(kTools, nullptr, 0, err) && g.on());
        const int32_t text[] = {12, 9, 12};
        CHECK(g.scan(text, 3, 0) == -1);
        const int32_t call[] = {11, 12};
        CHECK(g.scan(call, 2, 0) == 1);
        Draws d{{10}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn);
        CHECK(d.masks[0][10] == 0.0f && std::isinf(d.masks[0][12]));
    }
    {   // a reply of blocks: thinking blocks pass, the grammar holds the answer block, the ends wait for the value
        const PackVocab bv = load_blocks();
        CHECK(bv.block_header == 5 && bv.think_open == 6 && bv.answer_open == 7 && bv.think_close == 8);
        CHECK(bv.vocab->end_ids().size() == 2);   // the turn's end and the block's end
        const int64_t prompt[] = {10, 8};          // the user's turn closed
        Guard g(bv);
        CHECK(g.begin(jo, prompt, 2, err));
        const int32_t think[] = {5, 6, 10, 10, 8, 5, 6, 10, 8, 5, 7, 0, 2, 3};
        CHECK(g.scan(think, 14, 0) == -1);
        // mid-object: the turn's end and the block's end are refused, and the redraw's mask has neither
        const int32_t stop[] = {9};
        CHECK(g.scan(stop, 1, 0) == 0);
        Draws d{{4}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 4);
        CHECK(std::isinf(d.masks[0][9]) && std::isinf(d.masks[0][8]) && std::isinf(d.masks[0][5]) && d.masks[0][4] == 0.0f);
        const int32_t end_early[] = {8};
        CHECK(g.scan(end_early, 1, 0) == 0);
        Draws d2{{1}, {}, {}};
        CHECK(g.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == 1);
        // complete: the block's end, then only the turn's end
        const int32_t close[] = {8, 9};
        CHECK(g.scan(close, 2, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(jo, prompt, 2, err));
        const int32_t more[] = {5, 7, 0, 1, 8, 5};
        CHECK(h.scan(more, 6, 0) == 5);
    }
    {   // a reply of blocks: the answer right after the header (no text tag); the turn's end inside thinking is refused
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bare[] = {5, 0, 1, 8, 9};
        CHECK(g.scan(bare, 5, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t cut[] = {5, 6, 10, 9};
        CHECK(h.scan(cut, 4, 0) == 3);
        Draws d{{10}, {}, {}};
        int32_t tok = -1;
        CHECK(h.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn);
        CHECK(std::isinf(d.masks[0][9]) && d.masks[0][8] == 0.0f && d.masks[0][10] == 0.0f);
        // before a header only a header; after it, a tag or the value's first text
        Guard k(bv);
        CHECK(k.begin(jo, nullptr, 0, err));
        const int32_t text[] = {10};
        CHECK(k.scan(text, 1, 0) == 0);
        Draws d3{{5}, {}, {}};
        CHECK(k.redraw({}, d3.draw(), d3.read(), tok) == Redraw::drawn && tok == 5);
        CHECK(d3.masks[0][5] == 0.0f && std::isinf(d3.masks[0][0]) && std::isinf(d3.masks[0][6]));
        const int32_t text2[] = {10};
        CHECK(k.scan(text2, 1, 0) == 0);
        Draws d4{{6}, {}, {}};
        CHECK(k.redraw({}, d4.draw(), d4.read(), tok) == Redraw::drawn && tok == 6);
        CHECK(d4.masks[0][0] == 0.0f && d4.masks[0][6] == 0.0f && d4.masks[0][7] == 0.0f && std::isinf(d4.masks[0][10]));
    }
    {   // "think": false: no thinking block; the header takes the answer
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"json_object","think":false})", nullptr, 0, err));
        const int32_t think[] = {5, 6};
        CHECK(g.scan(think, 2, 0) == 1);
        const int32_t answer[] = {7, 0, 1, 8, 9};
        CHECK(g.scan(answer, 5, 0) == -1);
    }
    {   // "think": false without a grammar: only the thinking block is refused, right after a header
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"text","think":false})", nullptr, 0, err) && g.on());
        const int32_t ok[] = {5, 7, 10, 10, 8, 5, 10, 11, 9};   // text block, then a call-like block, then the end
        CHECK(g.scan(ok, 9, 0) == -1);
        Guard h(bv);
        CHECK(h.begin(R"({"kind":"text","think":false})", nullptr, 0, err));
        const int32_t bad[] = {5, 7, 10, 8, 5, 6};
        CHECK(h.scan(bad, 6, 0) == 5);
        Draws d{{7}, {}, {}};
        int32_t tok = -1;
        CHECK(h.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 7);
        CHECK(std::isinf(d.masks[0][6]) && d.masks[0][5] == 0.0f && d.masks[0][7] == 0.0f);
        const int64_t header[] = {5};
        Guard p(bv);   // a prompt that ends with a header: the first token is the block's
        CHECK(p.begin(R"({"kind":"text","think":false})", header, 1, err));
        const int32_t first[] = {6};
        CHECK(p.scan(first, 1, 0) == 0);
        Guard t(bv);   // thinking on: the text kind refuses nothing
        CHECK(t.begin(R"({"kind":"text"})", nullptr, 0, err) && !t.on());
    }
    {   // no calls: every block is a text block, the mask holds only its tag after a header
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"text","calls":false,"think":false})", nullptr, 0, err) && g.on());
        const int32_t ok[] = {5, 7, 10, 8, 5, 7, 10};
        CHECK(g.scan(ok, 7, 0) == -1);
        const int32_t bad[] = {8, 5, 10};
        CHECK(g.scan(bad, 3, 0) == 2);
        Draws d{{7}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 7);
        CHECK(d.masks[0][7] == 0.0f && std::isinf(d.masks[0][10]) && std::isinf(d.masks[0][6]));
    }
    {   // "think": false under a lazy tool grammar: free text until a call, the thinking block still refused
        const PackVocab bv = load_blocks();
        Guard g(bv);
        CHECK(g.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"auto","think":false})",
                      nullptr, 0, err) && g.on());
        const int32_t ok[] = {5, 7, 10, 10, 8, 5, 10};
        CHECK(g.scan(ok, 7, 0) == -1);
        const int32_t bad[] = {8, 5, 6};
        CHECK(g.scan(bad, 3, 0) == 2);
        Guard j(bv);   // after a header only a text block or the start of a tool's name
        CHECK(j.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"auto","think":false})",
                      nullptr, 0, err));
        const int32_t junk[] = {5, 0};
        CHECK(j.scan(junk, 2, 0) == 1);
        Guard r(bv);   // tool_choice required: no text block either
        CHECK(r.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"required","think":false})",
                      nullptr, 0, err));
        const int32_t txt[] = {5, 7};
        CHECK(r.scan(txt, 2, 0) == 1);
        Guard r2(bv);
        CHECK(r2.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"required","think":false})",
                       nullptr, 0, err));
        const int32_t call[] = {5, 10};
        CHECK(r2.scan(call, 2, 0) == -1);
        Guard k(bv);   // the thinking token never opens, whatever precedes it
        CHECK(k.begin(R"({"kind":"tools","tools":[{"name":"hello","parameters":{}}],"tool_choice":"auto","think":false})",
                      nullptr, 0, err));
        const int32_t mid[] = {5, 7, 10, 6};
        CHECK(k.scan(mid, 4, 0) == 3);
    }
    {   // tool_choice none: no grammar, the guard stays off
        Guard g(pv);
        CHECK(g.begin(R"({"kind":"tools","tools":[{"name":"f","parameters":{}}],"tool_choice":"none"})", nullptr, 0, err));
        CHECK(!g.on());
    }
    {   // a slot's guard is its own: two interleaved windows, one refused row each, the states stay apart
        Guard a(pv), b(pv);
        CHECK(a.begin(jo, nullptr, 0, err) && b.begin(jo, nullptr, 0, err));
        const int32_t wa[] = {0, 2, 12, 4};   // refused at row 2
        const int32_t wb[] = {0, 2, 3, 4};
        CHECK(a.scan(wa, 4, 0) == 2);
        CHECK(b.scan(wb, 4, 0) == -1);
        Draws d{{3}, {}, {}};
        int32_t tok = -1;
        CHECK(a.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 3);
        CHECK(d.masks[0][3] == 0.0f && std::isinf(d.masks[0][12]));
        const int32_t na[] = {4, 1};
        CHECK(a.scan(na, 2, 0) == -1);   // the corrected row 3 is what the slot continues from
        const int32_t nb[] = {1};
        CHECK(b.scan(nb, 1, 0) == -1);
        CHECK(a.misses() == 1 && b.misses() == 0);
    }
    {   // a draw refused once is drawn again under a freshly built mask; the guard stays on
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12, 0}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 0);
        CHECK(d.masks.size() == 2 && d.masks[0] == d.masks[1] && g.on() && g.fallbacks() == 0);
        const int32_t rest[] = {1, 8};
        CHECK(g.scan(rest, 2, 0) == -1);   // the object is complete: enforcement went on
    }
    {   // refused twice: the highest logit among the tokens the grammar accepts, never a refused one
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        d.logits[12] = 9.0f;   // refused, and the likeliest of all
        d.logits[2] = 4.0f;    // `"a"` opens no object either
        d.logits[0] = 1.0f;    // `{`: the only token the grammar accepts
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::fallback && tok == 0);
        CHECK(d.masks.size() == 2 && g.fallbacks() == 1 && g.on());
        const int32_t rest[] = {1, 8};
        CHECK(g.scan(rest, 2, 0) == -1);
    }
    {   // the fallback adds the request's own bias to the logits
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        int32_t tok = -1;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::fallback && tok == 0);
    }
    {   // no token allowed: the request's bias rules out every one the grammar allows
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = -INFINITY;   // `{` is the only token the grammar allows
        Draws d{{12}, {}, std::vector<float>(pv.vocab->size(), 0.0f)};
        int32_t tok = -7;
        CHECK(g.redraw(user, d.draw(), d.read(), tok) == Redraw::dead && tok == -7);
        CHECK(d.masks.empty() && !g.on());
    }
    {   // a failed draw or logits read is a failure, not a verdict on the grammar
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1, 0) == 0);
        Draws d{{12}, {}, {}};
        d.fail = true;
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::failed && g.on());
        Draws e{{12}, {}, {}};
        CHECK(g.redraw({}, e.draw(), [](std::vector<float>&) { return false; }, tok) == Redraw::failed);
    }
    {   // a first window's rows before the generated ones are prompt tokens: not fed to the grammar
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t rows[] = {12, 9, 0, 1};   // two prompt tokens the object grammar would refuse, then {}
        CHECK(g.scan(rows, 4, 2) == -1);
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        CHECK(h.scan(rows, 4, 0) == 0);          // fed from row 0 they are refused
        Guard k(pv);
        CHECK(k.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12, 9, 12};
        CHECK(k.scan(bad, 3, 2) == 2);           // the first generated row is the one reported
    }
    {   // the last think tag decides, however far back it is
        Guard g(pv);
        std::vector<int64_t> prompt = {6};
        for (int i = 0; i < 40; ++i) prompt.push_back(12);
        CHECK(g.begin(jo, prompt.data(), prompt.size(), err));
        const int32_t free_text[] = {12, 12, 7, 0, 1};
        CHECK(g.scan(free_text, 5, 0) == -1);   // still inside the block: free text until it closes
        Guard h(pv);
        std::vector<int64_t> closed = {6, 7};
        for (int i = 0; i < 40; ++i) closed.push_back(12);
        CHECK(h.begin(jo, closed.data(), closed.size(), err));
        const int32_t first[] = {12};
        CHECK(h.scan(first, 1, 0) == 0);        // the block closed long ago: enforced from the first token
    }
    {
        Guard g(pv);
        CHECK(!g.begin("{", nullptr, 0, err));
    }
    {   // Guard::propose_drafts & Guard::refine_drafts: pruning, forced completion, lazy triggers, thinking, blocks, and verify-loop parity
        const ToolForm saved_tf = tool_form();
        const ReplyForm saved_rf = reply_form();
        auto load_chars = []() {
            std::vector<std::string> ch;
            for (int c = 32; c <= 126; ++c) ch.push_back(std::string(1, (char) c));
            ch.push_back("\n");   // 95
            ch.push_back("\t");   // 96
            ch.push_back("");     // 97: eos
            ch.push_back("");     // 98: eos
            PackVocab cpv;
            cpv.vocab = std::make_shared<const Vocab>(std::move(ch), std::vector<int32_t>{97, 98});
            return cpv;
        };
        auto scan_text = [](Guard& g, const std::string& s) {
            std::vector<int32_t> ids;
            for (unsigned char c : s) {
                if (c >= 32 && c <= 126) ids.push_back((int32_t) (c - 32));
                else if (c == '\n') ids.push_back(95);
                else if (c == '\t') ids.push_back(96);
            }
            return g.scan(ids.data(), (int) ids.size(), 0);
        };
        ToolForm tf;
        tf.call_open = "<tool_call>\n";
        tf.call_close = "</tool_call>";
        tf.fn_open = "<function=";
        tf.fn_mid = ">\n";
        tf.fn_close = "</function>\n";
        tf.param_open = "<parameter=";
        tf.param_mid_text = ">\n";
        tf.param_mid_value = ">\n";
        tf.param_close = "\n</parameter>\n";
        tf.text_end = "\n</parameter>";
        tf.trigger = "<tool_call>";
        set_tool_form(tf);
        set_reply_form(ReplyForm());

        // Vocab ids:
        //  0: <tool_call>   1: </tool_call>  2: "\n"         3: <function=   4: get_
        //  5: weather       6: time          7: >\n          8: <parameter=  9: city
        // 10: unit         11: Paris        12: celsius     13: \n</parameter>\n
        // 14: </function>\n 15: hello       16: <think>     17: </think>    18: <eos>
        // 19: "get"        20: "_"          21: "wea"       22: "ther"      23: "{"
        // 24: "}"          25: "\""         26: "summary"   27: ":"         28: "ok"
        std::vector<std::string> vbytes = {
            "<tool_call>", "</tool_call>", "\n", "<function=", "get_",
            "weather", "time", ">\n", "<parameter=", "city",
            "unit", "Paris", "celsius", "\n</parameter>\n",
            "</function>\n", "hello", "<think>", "</think>", "",
            "get", "_", "wea", "ther", "{",
            "}", "\"", "summary", ":", "ok"
        };
        PackVocab dpv;
        dpv.vocab = std::make_shared<const Vocab>(vbytes, std::vector<int32_t>{18});
        dpv.think_open = 16;
        dpv.think_close = 17;

        const std::string two_tools =
            R"({"kind":"tools","tools":[)"
            R"({"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}},)"
            R"({"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}})"
            R"(],"tool_choice":"auto"})";

        // 1) Lazy trigger in lookahead: neural draft [<tool_call>] fires trigger on clone and appends "\n", "<function=", "get_"
        {
            Guard g(dpv);
            CHECK(g.begin(two_tools, nullptr, 0, err) && g.on());
            int32_t prop[8] = {};
            CHECK(g.propose_drafts(8, prop) == 0);   // inactive before trigger
            int32_t drafts[8] = {0};                 // [<tool_call>]
            const auto r = g.refine_drafts(drafts, 1, 8, true, true);
            CHECK(!r.pruned && r.added && r.n == 4);
            CHECK(drafts[0] == 0 && drafts[1] == 2 && drafts[2] == 3 && drafts[3] == 4);
            CHECK(g.drafts_pruned() == 0 && g.drafts_proposed() == 3);
            // Guard state itself was NOT mutated (still inactive, allows free text "hello")
            const int32_t free_tok[] = {15};
            CHECK(g.scan(free_tok, 1, 0) == -1);
        }
        // 2) Pre-verify pruning + forced completion; allow_append=false prunes only; allow_extend=false preserves valid drafts
        {
            Guard g(dpv);
            CHECK(g.begin(two_tools, nullptr, 0, err));
            const int32_t opened[] = {0, 2, 3, 4};   // <tool_call>\n<function=get_
            CHECK(g.scan(opened, 4, 0) == -1);
            // Drafts: ["weather", "hello"(illegal!), "Paris"] -> prune at 1, complete with ">\n", "<parameter=", "city", ">\n"
            int32_t d1[8] = {5, 15, 11};
            const auto r1 = g.refine_drafts(d1, 3, 8, true, true);
            CHECK(r1.pruned && r1.added && r1.n == 5);
            CHECK(d1[0] == 5 && d1[1] == 7 && d1[2] == 8 && d1[3] == 9 && d1[4] == 7);
            CHECK(g.drafts_pruned() == 2 && g.drafts_proposed() == 4);

            // allow_append=false: prunes illegal tail without appending
            int32_t d2[8] = {5, 15, 11};
            const auto r2 = g.refine_drafts(d2, 3, 8, false, true);
            CHECK(r2.pruned && !r2.added && r2.n == 1 && d2[0] == 5);

            // allow_extend=false (stochastic drawn_drafts): keeps valid draft [5] without appending,
            // but when draft 0 is illegal (kept == 0) still appends forced tokens if any.
            int32_t d3[8] = {5};
            const auto r3 = g.refine_drafts(d3, 1, 8, true, false);
            CHECK(!r3.pruned && !r3.added && r3.n == 1 && d3[0] == 5);
            // Advance past "weather" so forced prefix exists right at state 0: illegal draft 0 -> pruned to 0 -> appends forced!
            const int32_t wtok[] = {5};
            CHECK(g.scan(wtok, 1, 0) == -1);
            int32_t d4[8] = {15, 11};
            const auto r4_cap0 = g.refine_drafts(d4, 2, 0, true, true, false);
            CHECK(r4_cap0.pruned && !r4_cap0.added && r4_cap0.n == 0);
            int32_t d4_cap1[8] = {15, 11};
            const auto r4_cap1 = g.refine_drafts(d4_cap1, 2, 1, true, true, false);
            CHECK(r4_cap1.pruned && r4_cap1.added && r4_cap1.n == 1 && d4_cap1[0] == 7);
            const auto r4 = g.refine_drafts(d4, 2, 8, true, false);
            CHECK(r4.pruned && r4.added && r4.n == 4);
            CHECK(d4[0] == 7 && d4[1] == 8 && d4[2] == 9 && d4[3] == 7);
            // Every proposed token is accepted by Guard::scan
            CHECK(g.scan(d4, r4.n, 0) == -1);
        }
        // 3) Thinking block defers forced proposals; drafts crossing </think> prune illegal post-think tokens
        {
            const std::string jreq =
                R"({"kind":"json_schema","schema":{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"],"additionalProperties":false}})";
            const int64_t prompt[] = {16};   // open <think>
            Guard g(dpv);
            CHECK(g.begin(jreq, prompt, 1, err));
            int32_t prop[8] = {};
            CHECK(g.propose_drafts(8, prop) == 0);
            int32_t d[8] = {15, 17, 15, 23};   // hello, </think>, hello(illegal after </think>!), {
            const auto r = g.refine_drafts(d, 4, 8, true, true);
            // After </think>, '{' is strictly forced!
            CHECK(r.pruned && r.added && r.n == 3 && d[0] == 15 && d[1] == 17 && d[2] == 23);
        }
        // 4) Block-reply Phase::between forces block_header and stops at Phase::opened
        {
            ReplyForm rf;
            rf.header = "<|hdr|>";
            rf.think_open = "<|th|>";
            rf.think_close = "<|end|>";
            rf.answer_open = "<|txt|>";
            set_reply_form(rf);
            std::vector<std::string> bb = {"{", "}", "", "", "", "", ""};
            PackVocab bpv;
            bpv.vocab = std::make_shared<const Vocab>(bb, std::vector<int32_t>{6});
            bpv.block_header = 2;
            bpv.think_open = 3;
            bpv.think_close = 4;
            bpv.answer_open = 5;
            Guard g(bpv);
            CHECK(g.begin(jo, nullptr, 0, err));
            int32_t prop[4] = {};
            CHECK(g.propose_drafts(4, prop) == 1 && prop[0] == 2);
            set_reply_form(ReplyForm());
        }
        // 5) End-to-end simulated verify loop: 100% bitwise-identical token output with grammar drafting ON vs OFF,
        //    including BPE-split disagreement (target emits "get"+"_"+"wea"+"ther" while longest_match drafts "get_"+"weather")
        //    and noisy neural drafts that propose illegal tokens!
        {
            // Target token sequence (complete tool call with deliberate alternative BPE split "get"+"_"+"wea"+"ther")
            const std::vector<int32_t> target = {
                15, 0, 2, 3, 19, 20, 21, 22, 7, 8, 9, 7, 11, 13, 14, 1, 18
            };
            auto run_sim = [&](bool use_grammar_draft, bool noisy_drafter, int& windows_out, int& total_rows_out) {
                Guard g(dpv);
                CHECK(g.begin(two_tools, nullptr, 0, err));
                std::vector<int32_t> emitted;
                size_t pos = 0;
                windows_out = 0;
                total_rows_out = 0;
                const int max_win = 6;
                while (pos < target.size()) {
                    std::vector<int32_t> win(1, pos == 0 ? 15 : emitted.back());
                    // Optional noisy drafter: offers 3 drafts (sometimes wrong/illegal token 15)
                    if (noisy_drafter) {
                        for (int k = 0; k < 3; ++k) {
                            const size_t idx = pos + (size_t) k;
                            win.push_back((idx % 3 == 1) ? 15 : (idx < target.size() ? target[idx] : 18));
                        }
                    }
                    if (use_grammar_draft) {
                        const int n_in = (int) win.size() - 1;
                        win.resize((size_t) max_win, 0);
                        const auto gr = g.refine_drafts(win.data() + 1, n_in, max_win - 1, true, true);
                        win.resize((size_t) gr.n + 1);
                    }
                    const int T = (int) win.size();
                    ++windows_out;
                    total_rows_out += T;
                    // Target verify: row j predicts target[pos + j] if prefix win[1..j] matched target[pos..pos+j-1]
                    std::vector<int32_t> out(T, 18);
                    for (int j = 0; j < T; ++j) {
                        if (j > 0 && win[(size_t) j] != out[(size_t) j - 1]) {
                            out[(size_t) j] = 15;   // arbitrary divergent prediction after mismatch
                            continue;
                        }
                        out[(size_t) j] = (pos + (size_t) j < target.size()) ? target[pos + (size_t) j] : 18;
                    }
                    int a = 0;
                    while (a < T - 1 && win[(size_t) a + 1] == out[(size_t) a]) ++a;
                    CHECK(g.scan(out.data(), a + 1, 0) == -1);
                    for (int j = 0; j <= a; ++j) {
                        emitted.push_back(out[(size_t) j]);
                        ++pos;
                        if (out[(size_t) j] == 18) break;
                    }
                }
                return emitted;
            };
            int w_off = 0, r_off = 0, w_on = 0, r_on = 0;
            const auto seq_off = run_sim(false, false, w_off, r_off);
            const auto seq_on = run_sim(true, false, w_on, r_on);
            CHECK(seq_off == target && seq_on == target);   // 100% bitwise identical despite BPE split disagreement!
            CHECK(w_on < w_off);                            // strictly fewer decode windows!

            int wn_off = 0, rn_off = 0, wn_on = 0, rn_on = 0;
            const auto seqn_off = run_sim(false, true, wn_off, rn_off);
            const auto seqn_on = run_sim(true, true, wn_on, rn_on);
            CHECK(seqn_off == target && seqn_on == target); // 100% bitwise identical with noisy drafter too!
            CHECK(wn_on < wn_off && rn_on < rn_off);        // fewer windows AND fewer total verify rows!
        }
        {   // Fast paths: thinking passthrough + mid-window think_close, inactive regex trigger with long prose,
            // ban_think-only pruning, and record_stats=false.
            // 1. Thinking block with eager JSON grammar: pure think drafts pass through untouched; mid-window
            //    think_close followed by illegal JSON draft prunes and appends forced '{'.
            Guard gt(pv);
            const int64_t think_prompt[] = {6};   // <think>
            CHECK(gt.begin(jo, think_prompt, 1, err));
            int32_t td[6] = {12, 12, 12};
            auto r1 = gt.refine_drafts(td, 3, 6, true, true);
            CHECK(r1.n == 3 && !r1.pruned && !r1.added);
            int32_t out_p[4] = {};
            CHECK(gt.propose_drafts(4, out_p) == 0);   // nothing proposed while thinking
            int32_t td2[6] = {12, 7, 12};   // text, </think>, illegal 'hello' (grammar expects '{')
            auto r2 = gt.refine_drafts(td2, 3, 6, true, true);
            CHECK(r2.pruned && r2.added && r2.n == 3 && td2[0] == 12 && td2[1] == 7 && td2[2] == 0);

            // 2. record_stats=false leaves drafts_pruned() and drafts_proposed() untouched.
            const int64_t p0 = gt.drafts_pruned(), a0 = gt.drafts_proposed();
            int32_t td3[6] = {12, 7, 12};
            auto r3 = gt.refine_drafts(td3, 3, 6, true, true, false);
            CHECK(r3.pruned && r3.added && gt.drafts_pruned() == p0 && gt.drafts_proposed() == a0);

            // 3. Inactive lazy regex trigger with >64 bytes of prose: drafts pass cleanly without copying tail_.
            ToolForm rtf = saved_tf;
            rtf.trigger_pattern = R"(<tool_call>\s*)";
            set_tool_form(rtf);
            Guard gr(pv);
            const std::string regex_g =
                R"({"kind":"tools","tools":[{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}],"tool_choice":"auto"})";
            CHECK(gr.begin(regex_g, nullptr, 0, err));
            std::vector<int32_t> long_prose(32, 12);   // 32 * "hello" = 160 bytes in tail_
            CHECK(gr.scan(long_prose.data(), (int) long_prose.size(), 0) == -1);
            int32_t rd[4] = {12, 12, 12};
            auto rr = gr.refine_drafts(rd, 3, 4, true, true);
            CHECK(rr.n == 3 && !rr.pruned && !rr.added);
            CHECK(gr.propose_drafts(4, out_p) == 0);

            // 4. ban_think-only (!has_grammar_): prunes <think> without cloning GrammarState.
            set_reply_form({"<|thought|>", "<|end_block|>", "<|start|>", "<|answer|>"});
            const std::string bvocab =
                R"({"<|start|>":0,"<|thought|>":1,"<|end_block|>":2,"<|answer|>":3,"hello":4,"<|end|>":5})";
            const std::string btypes = "[3,3,3,3,1,3]";
            PackVocab bpv;
            CHECK(vocab_from_pack(bvocab, btypes, 6, {5}, bpv, err));
            Guard gb(bpv);
            CHECK(gb.begin(R"({"kind":"text","think":false})", nullptr, 0, err));
            CHECK(gb.on());
            int32_t bd[4] = {4, 1, 4};   // hello, <|thought|> (banned), hello
            auto rb = gb.refine_drafts(bd, 3, 4, true, true);
            CHECK(rb.pruned && !rb.added && rb.n == 1 && bd[0] == 4);
        }
        // 6) basalt-bench `-t grammar` schema: matches conv.ids multi-field JSON schema, tests kept/max_extend_kept
        //    gating, and verifies scan(..., count_window=false) does not double-count windows after redraw().
        {
            const PackVocab cpv = load_chars();
            const std::string bench_schema =
                R"({"kind":"json_schema","schema":{"type":"object","properties":{)"
                R"("topic":{"type":"string"},"summary":{"type":"string"},)"
                R"("comparison":{"type":"array","minItems":4,"items":{"type":"object","properties":{)"
                R"("dimension":{"type":"string"},"btree_behavior":{"type":"string"},)"
                R"("lsm_tree_behavior":{"type":"string"},)"
                R"("winner":{"type":"string","enum":["btree","lsm_tree","depends"]}},)"
                R"("required":["dimension","btree_behavior","lsm_tree_behavior","winner"],"additionalProperties":false}},)"
                R"("btree_worked_example":{"type":"string"},"lsm_tree_worked_example":{"type":"string"}},)"
                R"("required":["topic","summary","comparison","btree_worked_example","lsm_tree_worked_example"],)"
                R"("additionalProperties":false}})";
            Guard g(cpv);
            CHECK(g.begin(bench_schema, nullptr, 0, err));
            // After opening quote of required key "topic", "topic\"" is forced.
            CHECK(scan_text(g, "{\"") == -1);
            int32_t d[8] = {};
            const auto r = g.refine_drafts(d, 0, 8, true, true);
            CHECK(r.added && r.kept == 0 && r.n == 6);
            std::string forced;
            for (int i = 0; i < r.n; ++i) forced += cpv.vocab->bytes(d[i]);
            CHECK(forced == "topic\"");
            // Prefix confidence gating: with 2 surviving drafts ('t', 'o'), max_extend_kept=1 suppresses extension
            // while keeping the 2 legal drafts; max_extend_kept=2 allows extending "pic\"".
            int32_t d2[8] = {'t' - 32, 'o' - 32};
            const auto r_gate = g.refine_drafts(d2, 2, 8, true, true, false, 1);
            CHECK(!r_gate.pruned && !r_gate.added && r_gate.kept == 2 && r_gate.n == 2);
            const auto r_ext = g.refine_drafts(d2, 2, 8, true, true, false, 2);
            CHECK(!r_ext.pruned && r_ext.added && r_ext.kept == 2 && r_ext.n == 6);
            std::string forced2;
            for (int i = 0; i < r_ext.n; ++i) forced2 += cpv.vocab->bytes(d2[i]);
            CHECK(forced2 == "topic\"");
            // Post-redraw scan continuation: count_window=false advances grammar without incrementing windows().
            const int64_t w0 = g.windows();
            const int32_t bad_and_forced[4] = {'x' - 32, 'o' - 32, 'p' - 32, 'i' - 32};
            CHECK(g.scan(bad_and_forced, 4, 0, true) == 0 && g.windows() == w0 + 1);
            Draws dr{{'t' - 32}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, dr.draw(), dr.read(), tok) == Redraw::drawn && tok == 't' - 32);
            CHECK(g.scan(bad_and_forced, 4, 1, false) == -1 && g.windows() == w0 + 1);
            // Verify a complete schema-compliant reply (with 4 comparison items) is accepted end-to-end.
            Guard g2(cpv);
            CHECK(g2.begin(bench_schema, nullptr, 0, err));
            const std::string item =
                R"({"dimension":"d","btree_behavior":"b","lsm_tree_behavior":"l","winner":"depends"})";
            const std::string sample =
                R"({"topic":"t","summary":"s","comparison":[)" + item + "," + item + "," + item + "," + item +
                R"(],"btree_worked_example":"be","lsm_tree_worked_example":"le"})";
            CHECK(scan_text(g2, sample) == -1);
            const int32_t eos[] = {98};
            CHECK(g2.scan(eos, 1, 0) == -1);
        }
        set_tool_form(saved_tf);
        set_reply_form(saved_rf);
    }
    if (g_fail == 0) std::printf("grammar_guard_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
