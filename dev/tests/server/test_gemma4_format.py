"""Gemma 4's chat format: the reasoning its model opens where a request
turns it on, its calls of one arguments object, read, constrained and
rendered with its template (dev/tests/fixtures/chat_templates/gemma4.jinja)
as the server serves them."""

import json
import unittest
from dataclasses import replace
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from dev.tests import server_fixtures as fixtures
from dev.tests.tool_output import project, tool_policy
from server import constraints, tool_schema
from server import output as model_output
from server.chat_format import FLINT, GEMMA4, GEMMA_CALLS, QWEN
from server.chat_templates import ChatTemplates
from server.errors import APIError

TEMPLATE = (
    Path(__file__).resolve().parents[1] / "fixtures/chat_templates/gemma4.jinja"
).read_text()
# Gemma 4's control tokens, the special ones, and the tags its template
# writes in text, added tokens that are not special.
SPECIAL = (
    "<pad>",
    "<eos>",
    "<bos>",
    "<|tool>",
    "<tool|>",
    "<|think|>",
    "<|turn>",
    "<turn|>",
)
TAGS = (
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    '<|"|>',
    "<|channel>",
    "<channel|>",
)
Q = '<|"|>'
SCHEMAS = {
    "weather": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
    "time": {"type": "object", "properties": {}},
}


def gemma_tokenizer():
    """A byte-level BPE tokenizer with Gemma 4's added tokens, each kind as
    the installer derives it (install/gguf.py), and its chat template."""
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        ["call:weather{city:Paris,days:3} thought model user\n"],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    backend.add_special_tokens([AddedToken(text, normalized=False) for text in SPECIAL])
    backend.add_tokens([AddedToken(text, normalized=False) for text in TAGS])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<turn|>"
    )
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def gemma_format(tokenizer):
    """Gemma 4's chat format over `tokenizer`'s token IDs."""
    ids = tokenizer.convert_tokens_to_ids
    return replace(
        GEMMA4,
        vocabulary=len(tokenizer),
        stop_tokens=tuple((text, ids(text)) for text, _ in GEMMA4.stop_tokens),
        think_end_id=ids("<channel|>"),
        think_start_id=ids("<|channel>"),
        call_open_id=ids("<|tool_call>"),
    )


def gemma_call(name, arguments):
    """A call as Gemma 4's template writes it: keys bare, strings between
    <|"|>, other values as JSON."""

    def value(item):
        if isinstance(item, str):
            return Q + item + Q
        if isinstance(item, dict):
            return "{" + ",".join(f"{k}:{value(v)}" for k, v in item.items()) + "}"
        if isinstance(item, list):
            return "[" + ",".join(value(v) for v in item) + "]"
        return json.dumps(item)

    return f"<|tool_call>call:{name}{value(arguments)}<tool_call|>"


def split(text, size, thinking=False, tool_calls=True):
    """The reasoning and the answer ReasoningSplitter reads from `text` in
    pieces of `size` characters, in Gemma 4's format."""
    splitter = model_output.ReasoningSplitter(thinking, tool_calls, GEMMA4)
    parts = [
        part
        for offset in range(0, len(text), size)
        for part in splitter.put(text[offset : offset + size])
    ]
    parts += splitter.finish()
    return (
        "".join(value for kind, value in parts if kind == "reasoning_content"),
        "".join(value for kind, value in parts if kind == "content"),
    )


def gemma_project(text, size=None, incomplete=False, policy=None):
    return project(
        text,
        tool_policy(SCHEMAS) if policy is None else policy,
        size=size,
        incomplete=incomplete,
        syntax=GEMMA_CALLS,
        think_end=GEMMA4.think_end,
    )


class GemmaReasoningTests(unittest.TestCase):
    """Gemma 4's model opens its reasoning itself, <|channel>thought and a
    newline, and closes it with <channel|>; after a tool result a thinking
    request's prompt opens it."""

    def test_reasoning_is_the_channel_the_output_starts_with(self):
        call = gemma_call("weather", {"city": "Paris"})
        for text, expected in (
            ("<|channel>thought\nPlan.<channel|>Answer", ("Plan.", "Answer")),
            ("<|channel>thought\nPlan.<channel|>" + call, ("Plan.", call)),
            (
                "Answer <|channel>thought\nno<channel|>",
                ("", "Answer <|channel>thought\nno<channel|>"),
            ),
            ("<|chan", ("", "<|chan")),
        ):
            for size in range(1, len(text) + 2):
                with self.subTest(text=text, size=size):
                    self.assertEqual(split(text, size), expected)

    def test_a_prompt_that_opened_the_reasoning_reads_it_to_its_close(self):
        for size in (1, 4, 100):
            with self.subTest(size=size):
                self.assertEqual(
                    split("Plan.<channel|>Done.", size, thinking=True),
                    ("Plan.", "Done."),
                )


class GemmaCallReadingTests(unittest.TestCase):
    """Gemma 4's calls: call:, the function's name and one object of its
    arguments between <|tool_call> and <tool_call|>, read whole at the
    close, however the output is cut into pieces."""

    def test_calls_and_text_read_alike_in_pieces_of_any_size(self):
        arguments = {"city": 'Paris, "the" {city}', "days": 3}
        text = (
            "Let me look."
            + gemma_call("weather", arguments)
            + gemma_call("time", {})
            + "<channel|>Done."
        )
        expected = None
        for size in range(1, len(text) + 2):
            with self.subTest(size=size):
                content, calls, _ = gemma_project(text, size)
                read = (
                    content,
                    [
                        (c["function"]["name"], c["function"]["arguments"])
                        for c in calls
                    ],
                )
                expected = expected or read
                self.assertEqual(read, expected)
        content, calls = expected
        self.assertEqual(content, "Let me look.Done.")
        self.assertEqual(
            calls,
            [("weather", json.dumps(arguments, separators=(",", ":"))), ("time", "{}")],
        )

    def test_the_arguments_object_reads_as_json(self):
        read = model_output.read_object_arguments
        for text, expected in (
            ("{}", {}),
            (
                f"{{a:{Q}x, y{Q},b:-1.5e3,c:true,d:null,e:[1,{Q}z{Q},[]],f:{{g:{Q}{{}}{Q}}}}}",
                {
                    "a": "x, y",
                    "b": -1500.0,
                    "c": True,
                    "d": None,
                    "e": [1, "z", []],
                    "f": {"g": "{}"},
                },
            ),
            (f"{{{Q}two words{Q}:1}}", {"two words": 1}),
            ("{a:1,a:2}", {"a": 1}),
            (" { a : 1 } ", {"a": 1}),
            ("{a:}", None),
            ("{a:1", None),
            ("{a:NaN}", None),
            ("{a:01}", None),
            ("{a:1}x", None),
            (f"{{a:{Q}open}}", None),
            ("[1]", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(read(text), expected)

    def test_a_call_whose_arguments_are_no_object_has_none(self):
        _, calls, _ = gemma_project("<|tool_call>call:time{oops<tool_call|>")
        self.assertEqual(calls[0]["function"]["arguments"], "{}")

    def test_output_that_ends_in_a_call_closes_it_cut_output_keeps_it_open(self):
        text = f"<|tool_call>call:weather{{city:{Q}Paris{Q}}}"
        _, calls, _ = gemma_project(text)
        self.assertEqual(calls[0]["function"]["arguments"], '{"city":"Paris"}')
        _, calls, _ = gemma_project(text, incomplete=True)
        self.assertEqual(calls[0]["function"]["arguments"], "{")

    def test_without_tools_a_call_is_text(self):
        text = gemma_call("time", {})
        content, calls, _ = project(
            text, None, syntax=GEMMA_CALLS, think_end=GEMMA4.think_end
        )
        self.assertEqual((content, calls), (text, []))


class GemmaGrammarTests(unittest.TestCase):
    """Gemma 4's constrained output: its optional reasoning, then calls of
    free arguments; a strict tool has no grammar in its layout yet."""

    @classmethod
    def setUpClass(cls):
        cls.tokenizer = gemma_tokenizer()
        cls.chat_format = gemma_format(cls.tokenizer)
        cls.factory = constraints.ConstraintFactory(cls.tokenizer, cls.chat_format)

    def policy(self, choice="auto", parallel=True, strict=False):
        tools = [
            {
                "type": "function",
                "function": {"name": name, "parameters": schema, "strict": strict},
            }
            for name, schema in SCHEMAS.items()
        ]
        return tool_schema.normalize_tools(tools, choice, parallel)[1]

    def accepts(self, grammar, text):
        matcher = self.factory.create(grammar).matcher
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        return matcher.consume_tokens(tokens) and matcher.is_accepting()

    def test_required_calls_follow_an_optional_reasoning(self):
        grammar = tool_schema.tool_grammar(
            self.policy("required"), False, chat_format=self.chat_format
        )
        call = gemma_call("weather", {"city": "Paris", "days": 3})
        for text, accepted in (
            (call, True),
            ("<|channel>thought\nParis.<channel|>" + call, True),
            (call + "\n" + gemma_call("time", {}), True),
            ("Sure. " + call, False),
            ("<|tool_call>call:other{}<tool_call|>", False),
            ("<|channel>thought\nno call<channel|>", False),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.accepts(grammar, text), accepted)

    def test_what_the_grammar_writes_reads_back_as_written(self):
        arguments = {"city": "New York", "days": 2}
        grammar = tool_schema.tool_grammar(
            self.policy({"type": "function", "function": {"name": "weather"}}),
            False,
            chat_format=self.chat_format,
        )
        text = gemma_call("weather", arguments)
        self.assertTrue(self.accepts(grammar, text))
        _, calls, _ = gemma_project(text)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), arguments)

    def test_text_cannot_open_a_call_a_single_call_may_not_follow(self):
        grammar = tool_schema.tool_grammar(
            self.policy(parallel=False), False, chat_format=self.chat_format
        )
        self.assertTrue(self.accepts(grammar, "Hi." + gemma_call("time", {})))
        self.assertFalse(
            self.accepts(grammar, gemma_call("time", {}) + "x" + gemma_call("time", {}))
        )

    def test_a_strict_tool_is_refused(self):
        with self.assertRaisesRegex(APIError, "strict tools are not supported"):
            tool_schema.tool_grammar(
                self.policy("required", strict=True),
                False,
                chat_format=self.chat_format,
            )

    def test_a_response_schema_follows_the_optional_reasoning(self):
        grammar = tool_schema.json_grammar(
            {"type": "object"}, False, chat_format=self.chat_format
        )
        self.assertTrue(self.accepts(grammar, '<|channel>thought\nx<channel|>{"a":1}'))
        self.assertFalse(self.accepts(grammar, '{"a":1}<|channel>'))


class GemmaTokenizerContractTests(unittest.TestCase):
    def test_gemma_s_tokens_are_checked_against_its_format(self):
        tokenizer = gemma_tokenizer()
        chat_format = gemma_format(tokenizer)
        constraints.validate_tokenizer(tokenizer, chat_format)
        for field, refusal in (
            ("think_start_id", "must begin '<|channel>thought\\\\n'"),
            ("think_end_id", "must encode '<channel|>'"),
            ("call_open_id", "must encode '<|tool_call>'"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                    fixtures.engine_runtime.EngineUnhealthy, refusal
                ):
                    constraints.validate_tokenizer(
                        tokenizer,
                        replace(
                            chat_format, **{field: getattr(chat_format, field) + 1}
                        ),
                    )

    def test_the_real_ids_are_gemma_s(self):
        self.assertEqual(
            (GEMMA4.vocabulary, GEMMA4.stop_ids, GEMMA4.think_start_id),
            (262144, (106, 1, 50), 100),
        )
        self.assertEqual((GEMMA4.think_end_id, GEMMA4.call_open_id), (101, 48))
        self.assertTrue(GEMMA4.reasoning_switch)
        self.assertFalse(GEMMA4.calls_end_reasoning)
        self.assertTrue(QWEN.reasoning_switch)
        self.assertFalse(FLINT.reasoning_switch)


class GemmaPromptTests(unittest.TestCase):
    """Gemma 4's template renders as shipped: a request turns its reasoning
    on and off, and after a tool result the model's turn goes on."""

    def frontend(self):
        tokenizer = gemma_tokenizer()
        return fixtures.make_frontend(
            tokenizer,
            None,
            "test-model",
            4096,
            10,
            2,
            vision=False,
            chat_format=gemma_format(tokenizer),
        )

    def test_only_gemma_s_template_continues_after_tools(self):
        self.assertTrue(
            ChatTemplates(gemma_tokenizer()).select(None).continues_after_tools
        )
        from dev.tests.server.test_chat_formats import flint_tokenizer

        self.assertFalse(
            ChatTemplates(flint_tokenizer()).select(None).continues_after_tools
        )

    def test_a_request_turns_the_reasoning_on_and_off(self):
        frontend = self.frontend()
        for options, opens in (
            ({}, False),
            ({"reasoning_effort": "none"}, False),
            ({"reasoning_effort": "high"}, True),
            ({"chat_template_kwargs": {"enable_thinking": True}}, True),
        ):
            with self.subTest(**options):
                body = fixtures.chat_body(**options)
                job = frontend.prepare(body, deadline=fixtures.FOREVER)
                prompt = frontend.apply_template(body, deadline=fixtures.FOREVER)
                # The model opens the reasoning itself where it is on; the
                # prompt closes an empty block where it is off.
                self.assertFalse(job.thinking)
                self.assertEqual("<|think|>" in prompt, opens)
                self.assertEqual(
                    prompt.endswith("<|turn>model\n<|channel>thought\n<channel|>"),
                    not opens,
                )

    def test_after_a_tool_result_the_turn_goes_on(self):
        frontend = self.frontend()
        body = {
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "arguments": '{"city": "Paris", "days": 2}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": SCHEMAS["weather"]},
                }
            ],
        }
        for effort, thinking in (("none", False), ("high", True)):
            with self.subTest(effort=effort):
                request = fixtures.chat_body(**body, reasoning_effort=effort)
                prompt = frontend.apply_template(request, deadline=fixtures.FOREVER)
                job = frontend.prepare(request, deadline=fixtures.FOREVER)
                self.assertIn(
                    gemma_call("weather", {"city": "Paris", "days": 2}), prompt
                )
                self.assertEqual(prompt.count("<|turn>model"), 1)
                # A thinking request's prompt opens the reasoning there.
                self.assertEqual(job.thinking, thinking)
                self.assertEqual(prompt.endswith("<|channel>thought\n"), thinking)

    def test_scores_are_read_after_the_empty_block_the_prompt_closes(self):
        frontend = self.frontend()
        judgment, _ = frontend.prepare_judgment(
            fixtures.judgment_body(),
            deadline=fixtures.FOREVER,
            disconnected=fixtures.stays_connected,
        )
        prompt = frontend.tokenizer.decode(judgment.prompt_tokens)
        self.assertTrue(prompt.endswith("<|turn>model\n<|channel>thought\n<channel|>"))
        self.assertEqual(prompt.count("<|channel>"), 1)


class GemmaServingTests(fixtures.HarnessTestCase):
    """Gemma 4's output through the server: the reasoning it opens and its
    calls, read from the tokens the engine returns."""

    FRAGMENTS = {
        40: "<|channel>",
        41: "thought\nCheck the weather.",
        42: "<channel|>",
        43: "Let me look.",
        44: "<|tool_call>call:wea",
        45: f"ther{{city:{Q}Par",
        46: f"is{Q},days:3}}<tool_call|>",
        # The stop token the model writes after its calls, text to its
        # tokenizer.
        50: "<|tool_response>",
    }
    CHAT_FORMAT = replace(GEMMA4, think_start_id=40, think_end_id=42, call_open_id=44)

    def test_reasoning_text_and_a_call_read_from_the_output(self):
        tokenizer = fixtures.TemplateTokenizer(TEMPLATE)
        tokenizer.fragments = self.FRAGMENTS
        tokenizer.backend_tokenizer = fixtures.byte_backend(self.FRAGMENTS)
        output = [[40], [41], [42], [43], [44], [45], [46], [50]]
        harness = self.harness(
            fixtures.FakeRuntime(fixtures.Plan(output)),
            tokenizer=tokenizer,
            chat_format=self.CHAT_FORMAT,
        )
        body = fixtures.chat_body(
            reasoning_effort="high",
            tools=[
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": SCHEMAS["weather"]},
                }
            ],
        )
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        message = response["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "Check the weather.")
        self.assertEqual(message["content"], "Let me look.")
        self.assertEqual(
            [
                (call["function"]["name"], call["function"]["arguments"])
                for call in message["tool_calls"]
            ],
            [("weather", '{"city":"Paris","days":3}')],
        )
        self.assertEqual(
            response["usage"]["completion_tokens_details"]["reasoning_tokens"], 1
        )


if __name__ == "__main__":
    unittest.main()
