"""serve/test_gemma4_parser.py - Gemma 4's output parser: the call wrapper, the argument dialect, the thought channel.

The form (serve/toolformat.py's "gemma4"): a call is `<|tool_call>call:NAME{args}<tool_call|>`, args in the
template's dialect - bare keys, strings wrapped in the `<|"|>` quote special token, JSON-like values; a thought is
`<|channel>thought ... <channel|>`.  The golden events (chunked feeds included) are serve/tool_parser_golden.json's
"gemma4" section; this file pins the details around them.

    python -m unittest serve.test_gemma4_parser -v
"""
from __future__ import annotations

import unittest

from serve.frontend import Gemma4OutputParser, ToolCall, gemma4_call

TOOLS = [{"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                 "days": {"type": "integer"}}}},
         {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                                "content": {"type": "string"}}}}]


def events_of(raw: str, chunk: int = 0, thinking: bool = False, **kw) -> list:
    p = Gemma4OutputParser(thinking=thinking, tools=TOOLS, **kw)
    events = []
    if chunk:
        for i in range(0, len(raw), chunk):
            events += p.feed(raw[i:i + chunk])
    else:
        events += p.feed(raw)
    events += p.finish()
    # adjacent events of one kind merge (a chunked feed splits the text, not the reading); the call's random
    # id is not part of the shape: (name, arguments) compares
    out: list = []
    for e in events:
        if e.kind == "tool_call":
            out.append((e.kind, "", (e.call.name, e.call.arguments)))
        elif out and out[-1][0] == e.kind:
            out[-1] = (e.kind, out[-1][1] + e.text, out[-1][2])
        else:
            out.append((e.kind, e.text, None))
    return out


class Dialect(unittest.TestCase):
    def test_the_template_shapes(self):
        # the dialect the template's format_argument writes: bare keys, <|"|> strings, JSON values
        body = 'call:get_weather{city:<|"|>Hanoi<|"|>,days:3}'
        call = gemma4_call(body)
        self.assertEqual((call.name, call.arguments), ("get_weather", {"city": "Hanoi", "days": 3}))

    def test_values(self):
        body = ('call:write_file{path:<|"|>a.txt<|"|>,i:0,n:-2.5,e:1e3,t:true,f:false,z:null,'
                'o:{k:<|"|>v<|"|>},a:[<|"|>x<|"|>,1,{d:2}],empty:{},ea:[]}')
        call = gemma4_call(body)
        self.assertEqual(call.arguments, {
            "path": "a.txt", "i": 0, "n": -2.5, "e": 1000.0, "t": True, "f": False, "z": None,
            "o": {"k": "v"}, "a": ["x", 1, {"d": 2}], "empty": {}, "ea": []})
        self.assertIsInstance(call.arguments["i"], int)
        self.assertIsInstance(call.arguments["n"], float)

    def test_unicode_and_newlines_in_strings(self):
        call = gemma4_call('call:write_file{content:<|"|>tiếng Việt\nsecond line<|"|>}')
        self.assertEqual(call.arguments["content"], "tiếng Việt\nsecond line")

    def test_json_drift_reads_too(self):
        # a model that drifts to JSON spelling (quoted keys, " strings) still reads
        call = gemma4_call('call:get_weather{"city": "Paris", "days": 3}')
        self.assertEqual(call.arguments, {"city": "Paris", "days": 3})

    def test_not_the_dialect_is_none(self):
        for body in ("", "call:", "call:get_weather", "call:{city:1}", "get_weather{city:1}",
                     "call:get_weather{city:1", "call:get_weather{city:}", "call:get_weather{1:city}",
                     'call:get_weather{city:<|"|>unclosed}'):
            with self.subTest(body):
                self.assertIsNone(gemma4_call(body))

    def test_an_empty_call_reads(self):
        call = gemma4_call("call:get_weather{}")
        self.assertEqual((call.name, call.arguments), ("get_weather", {}))


class Calls(unittest.TestCase):
    def test_one_call(self):
        evs = events_of('<|tool_call>call:get_weather{city:<|"|>Hanoi<|"|>}<tool_call|>')
        self.assertEqual([e[0] for e in evs], ["tool_call"])
        self.assertEqual(evs[0][2], ("get_weather", {"city": "Hanoi"}))
        p = Gemma4OutputParser(tools=TOOLS)
        call = p.feed('<|tool_call>call:get_weather{city:<|"|>Hanoi<|"|>}<tool_call|>')[0].call
        self.assertTrue(call.id.startswith("call_"))

    def test_text_around_calls(self):
        evs = events_of('Sure!<|tool_call>call:get_weather{days:3}<tool_call|> done')
        self.assertEqual([(k, t) for k, t, _ in evs],
                         [("content", "Sure!"), ("tool_call", ""), ("content", " done")])

    def test_two_calls(self):
        evs = events_of('<|tool_call>call:get_weather{days:1}<tool_call|> then '
                        '<|tool_call>call:write_file{path:<|"|>a<|"|>}<tool_call|>')
        self.assertEqual([e[2][0] for e in evs if e[0] == "tool_call"], ["get_weather", "write_file"])

    def test_undeclared_tool_stays_text(self):
        p = Gemma4OutputParser(tools=TOOLS)
        evs = p.feed('<|tool_call>call:launch_missiles{x:1}<tool_call|>') + p.finish()
        self.assertEqual([(e.kind, e.text) for e in evs],
                         [("content", '<|tool_call>call:launch_missiles{x:1}<tool_call|>')])
        self.assertEqual(p.unread, 1)

    def test_no_tools_declared_only_when_off(self):
        p = Gemma4OutputParser(tools=[], declared_only=True)
        evs = p.feed('<|tool_call>call:get_weather{days:1}<tool_call|>') + p.finish()
        self.assertEqual([e.kind for e in evs], ["content"])
        self.assertEqual(p.unread, 1)
        p = Gemma4OutputParser(tools=[], declared_only=False)
        evs = p.feed('<|tool_call>call:get_weather{days:1}<tool_call|>') + p.finish()
        self.assertEqual([e.kind for e in evs], ["tool_call"])

    def test_deferred_tools_call_anyway(self):
        p = Gemma4OutputParser(tools=TOOLS, deferred=True)
        evs = p.feed('<|tool_call>call:launch_missiles{x:1}<tool_call|>') + p.finish()
        self.assertEqual([e.kind for e in evs], ["tool_call"])

    def test_malformed_body_stays_text(self):
        p = Gemma4OutputParser(tools=TOOLS)
        evs = p.feed('<|tool_call>call:get_weather{city:<|"|>Paris}<tool_call|>') + p.finish()
        self.assertEqual([e.kind for e in evs], ["content"])
        self.assertEqual(p.unread, 1)

    def test_unclosed_call_is_text_at_the_end(self):
        p = Gemma4OutputParser(tools=TOOLS)
        evs = p.feed('<|tool_call>call:get_weather{city:') + p.finish()
        self.assertEqual([(e.kind, e.text) for e in evs], [("content", "<|tool_call>call:get_weather{city:")])
        self.assertEqual(p.unread, 1)

    def test_a_call_inside_a_thought_is_thought_text(self):
        # the channel closes before the answer: a wrapper written inside the thought is reasoning text, and the
        # call reads after `<channel|>` (the form's own order)
        evs = events_of('<|channel>thought\nI should call<|tool_call>call:get_weather{days:2}<tool_call|>'
                        '<channel|><|tool_call>call:get_weather{days:2}<tool_call|>done', thinking=True)
        self.assertEqual([(k, t) for k, t, _ in evs],
                         [("reasoning", "I should call<|tool_call>call:get_weather{days:2}<tool_call|>"),
                          ("tool_call", ""), ("content", "done")])

    def test_stream_tools_makes_no_difference(self):
        # the dialect is not JSON: the call is atomic, no tool_start/tool_args pieces to assemble
        raw = 'x<|tool_call>call:get_weather{days:1}<tool_call|>y'
        self.assertEqual(events_of(raw, 0, stream_tools=True), events_of(raw, 0, stream_tools=False))


class Streaming(unittest.TestCase):
    def test_a_partial_opener_is_never_shown(self):
        p = Gemma4OutputParser(tools=TOOLS)
        evs = p.feed("hi <|tool_")
        self.assertEqual([(e.kind, e.text) for e in evs], [("content", "hi ")])  # the text before: shown
        self.assertEqual(p.buf, "<|tool_")                                       # the partial wrapper: held
        self.assertFalse(p.clean)
        self.assertEqual(p.feed("cal"), [])                       # still a prefix of the wrapper
        evs = p.feed("l>call:get_weather{days:1}<tool_call|>")
        self.assertEqual([e.kind for e in evs], ["tool_call"])
        self.assertTrue(p.clean)

    def test_a_partial_thought_opener_is_held(self):
        p = Gemma4OutputParser(tools=TOOLS)
        self.assertEqual(p.feed("<|chan"), [])
        self.assertEqual(p.feed("nel>"), [])
        evs = p.feed("thought\nhmm")
        self.assertEqual([(e.kind, e.text) for e in evs], [("reasoning", "hmm")])  # streamed as it is written
        evs = p.feed("<channel|>text")
        self.assertEqual([(e.kind, e.text) for e in evs], [("content", "text")])

    def test_chunked_feeds_agree_with_the_whole(self):
        raw = ('Sure!<|tool_call>call:get_weather{city:<|"|>Hanoi<|"|>,days:3}<tool_call|> then '
               '<|channel>thought\nhmm<channel|> back <|tool_call>call:write_file{path:<|"|>a<|"|>}<tool_call|>')
        whole = events_of(raw)
        for chunk in (2, 5, 13):
            with self.subTest(chunk):
                self.assertEqual(events_of(raw, chunk), whole)

    def test_lookalike_tags_are_text(self):
        # <|tool_response> and a call that never opens: neither is the call wrapper
        evs = events_of('<|tool_response>response:get_weather{value:1}<tool_response|>')
        self.assertEqual([(k, t) for k, t, _ in evs],
                         [("content", '<|tool_response>response:get_weather{value:1}<tool_response|>')])


class ThoughtChannel(unittest.TestCase):
    def test_the_name_is_metadata(self):
        evs = events_of('<|channel>thought\nLet me think<channel|>answer', thinking=True)
        self.assertEqual([(k, t) for k, t, _ in evs], [("reasoning", "Let me think"), ("content", "answer")])

    def test_an_empty_thought_emits_nothing(self):
        evs = events_of('<|channel>thought\n<channel|>hi', thinking=True)
        self.assertEqual([(k, t) for k, t, _ in evs], [("content", "hi")])

    def test_a_thought_ended_by_the_output_stays_reasoning(self):
        evs = events_of('<|channel>thought\nstill thinking', thinking=True)
        self.assertEqual([(k, t) for k, t, _ in evs], [("reasoning", "still thinking")])

    def test_another_channel_name_is_the_thoughts_text(self):
        evs = events_of('<|channel>default\nthe words<channel|>after', thinking=True)
        self.assertEqual([(k, t) for k, t, _ in evs], [("reasoning", "default\nthe words"), ("content", "after")])

    def test_the_output_ending_inside_the_name_drops_it(self):
        evs = events_of('<|channel>thought', thinking=True)
        self.assertEqual(evs, [])

    def test_thinking_on_but_answering_directly_is_content(self):
        # the state follows the output's own tags: a direct answer is never held as reasoning
        evs = events_of('direct answer', thinking=True)
        self.assertEqual([(k, t) for k, t, _ in evs], [("content", "direct answer")])

    def test_thinking_off_and_a_thought_anyway(self):
        evs = events_of('<|channel>thought\nhmm<channel|>answer', thinking=False)
        self.assertEqual([(k, t) for k, t, _ in evs], [("reasoning", "hmm"), ("content", "answer")])


class Interface(unittest.TestCase):
    """The attributes and methods server.py reads off whichever parser class it picked."""

    def test_the_surface_server_reads(self):
        p = Gemma4OutputParser(thinking=True, tools=TOOLS, stream_tools=True, recover=True,
                               declared_only=False, deferred=False)
        for attr in ("state", "buf", "clean", "pending", "rescued", "refused", "notes", "unread", "stray_think"):
            self.assertTrue(hasattr(p, attr), attr)
        self.assertEqual(p.state, "content")
        self.assertEqual(p.pending, [])
        self.assertTrue(p.clean)
        p.feed("<|channel>thought\nx")
        self.assertEqual(p.state, "reasoning")
        self.assertTrue(p.clean)                        # the thought streamed as it was written: nothing held
        p.feed("<channel|>")
        self.assertEqual(p.state, "content")
        self.assertTrue(p.clean)
        self.assertEqual(p.finish(), [])

    def test_a_service_with_the_gemma4_template_picks_it(self):
        from serve import toolformat
        from serve.frontend import parser_for_template
        src = "{% if tools %}<|tool_call>call:{{ name }}{}<tool_call|>{% endif %}"
        self.assertEqual(toolformat.tool_format(src), "gemma4")
        self.assertIs(parser_for_template(src), Gemma4OutputParser)


if __name__ == "__main__":
    unittest.main()