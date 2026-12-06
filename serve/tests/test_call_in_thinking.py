"""A call tag the model writes inside its thinking is a call: it ends the thinking, and the text after it up to the
thinking's end tag is still thinking. A tag the thinking only mentions, mid-line, in code, or with no name behind it,
is text the model writes about."""
import unittest

from serve.frontend import CALL_END, CALL_START, FUNC_END, FUNC_START, OutputParser, PARAM_END, PARAM_START, THINK_END

TOOLS = [{"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}}]
# Tags are assembled from the module's own constants: a complete tag written out here would be parsed as a nested
# tool call by the harness that runs this file, and it would corrupt the file.
CALL = (CALL_START + "\n" + FUNC_START + "bash>\n" + PARAM_START + "command>\nls -la\n" + PARAM_END
        + "\n" + FUNC_END + "\n" + CALL_END)
WIDTHS = (1, 2, 3, 7, 100_000)


def parse(text, width, stream_tools=True):
    p = OutputParser(thinking=True, tools=TOOLS, stream_tools=stream_tools)
    evs = []
    for i in range(0, len(text), width):
        evs += p.feed(text[i:i + width])
    return p, evs + p.finish()


def joined(evs, kind):
    return "".join(e.text or "" for e in evs if e.kind == kind)


def calls(evs):
    return [e.call for e in evs if e.kind == "tool_call"]


class CallInsideTheThinking(unittest.TestCase):
    def test_the_call_is_a_call_and_ends_the_thinking(self):
        text = "let me look\n" + CALL
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(stream_tools=stream_tools, width=width):
                    p, evs = parse(text, width, stream_tools)
                    self.assertEqual(joined(evs, "reasoning"), "let me look\n")
                    self.assertEqual(joined(evs, "content"), "")
                    self.assertEqual([c.name for c in calls(evs)], ["bash"])
                    self.assertEqual(calls(evs)[0].arguments, {"command": "ls -la"})
                    self.assertEqual(p.state, "content")

    def test_the_thinking_after_the_call_is_thinking(self):
        # the model goes on thinking after its call: up to its think-end tag that is reasoning, and that tag is
        # the thinking's end, not the answer's
        text = "plan\n" + CALL + "\nmore\n" + THINK_END + "\n\nanswer"
        for stream_tools in (False, True):
            for width in WIDTHS:
                with self.subTest(stream_tools=stream_tools, width=width):
                    _, evs = parse(text, width, stream_tools)
                    self.assertEqual(joined(evs, "reasoning"), "plan\nmore\n")
                    self.assertEqual(joined(evs, "content"), "answer")
                    self.assertEqual([c.name for c in calls(evs)], ["bash"])

    def test_two_calls_written_inside_the_thinking(self):
        text = "plan\n" + CALL + "\n" + CALL
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.arguments["command"] for c in calls(evs)], ["ls -la", "ls -la"])
                self.assertEqual(joined(evs, "reasoning"), "plan\n")

    def test_a_quoted_call_in_a_fence_stays_thinking(self):
        text = ("the format is:\n\n```\n" + CALL + "\n```\n\nthat is how I call it\n" + THINK_END + "\n\n" + CALL)
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])     # only the real one
                self.assertIn(CALL_START, joined(evs, "reasoning"))
                self.assertEqual(joined(evs, "reasoning"), text[:text.index(THINK_END)])

    def test_a_quoted_call_in_an_inline_span_stays_thinking(self):
        text = ("a call starts with `" + CALL_START + "\n" + FUNC_START + "write>\n" + PARAM_START
                + "path>\nfile.txt\n" + PARAM_END + "\n" + PARAM_START + "content>\nand a name\n" + THINK_END
                + "\n\nanswer")
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), text[:text.index(THINK_END)])
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_mention_in_prose_stays_thinking(self):
        # mid-line the opener is text; on its own line it is still text when no name follows it
        text = ("I could write " + CALL_START + " mid-line, or on its own line\n" + CALL_START
                + "\nwith no name behind it\n" + THINK_END + "\n\nanswer")
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(calls(evs), [])
                self.assertEqual(joined(evs, "reasoning"), text[:text.index(THINK_END)])
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_thinking_only_backtick_span_hides_no_real_call_after_it(self):
        # the span closes on its own line: the call that follows it on a new line is real
        text = ("note `quoted` text\n" + CALL + "\n" + THINK_END + "\n\nanswer")
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual([c.name for c in calls(evs)], ["bash"])
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_malformed_call_inside_the_thinking_is_rethrown_as_thinking(self):
        # the name never closes: the body ends at the first call close, the parse fails, and the raw tags come back
        # as reasoning so the rest of the thinking and the answer still parse
        raw = CALL_START + "\n" + FUNC_START + "bash\n" + CALL_END
        text = "plan\n" + raw + "\nmore\n" + THINK_END + "\n\nanswer"
        for width in WIDTHS:
            with self.subTest(width=width):
                _, evs = parse(text, width)
                self.assertEqual(calls(evs), [])
                # the newline after the rethrown tags is the lead strip after a call
                self.assertEqual(joined(evs, "reasoning"), "plan\n" + raw + "more\n")
                self.assertEqual(joined(evs, "content"), "answer")

    def test_a_malformed_call_in_the_answer_is_rethrown_as_text(self):
        raw = CALL_START + "\n" + FUNC_START + "bash\n" + CALL_END
        p = OutputParser(thinking=False, tools=TOOLS, stream_tools=False)
        evs = p.feed("answer " + raw + " tail") + p.finish()
        self.assertEqual(calls(evs), [])
        self.assertEqual(joined(evs, "content"), "answer " + raw + " tail")


if __name__ == "__main__":
    unittest.main()
