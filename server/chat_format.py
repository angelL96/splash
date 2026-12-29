"""The chat format of each model family Splash serves (install/families.py):
how its model frames reasoning and lays out tool calls, which the server
reads its output by and constrains it to, and the tokens it shares with the
engine and the tokenizer.

A format's token IDs are the engine's: the vocabulary and stop tokens of the
family's target layout (runtime/model/), and the tokens its tokenizer must
encode the template's tags as, which startup checks
(constraints.validate_tokenizer). It imports only the standard library, as
the installer reads it through families.py."""

from dataclasses import dataclass

# The tags Qwen's and Flint's templates frame reasoning and calls with, each
# one token of its tokenizer: a think block, and a call's opening and close.
# A format names its own (ChatFormat.think_start and the rest).
THINK_START = "<think>"
THINK_END = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"


@dataclass(frozen=True, kw_only=True)
class ToolCallSyntax:
    """How a family's chat template lays a tool call out between
    TOOL_CALL_OPEN and TOOL_CALL_CLOSE: name_open, the function's name and
    name_close, then each argument, then arguments_close. An argument is
    key_open, its name and key_close, then value_open, its value and
    value_close. Grammars write calls that way (tool_schema.py), and the
    projector reads them that way (output.py)."""

    name_open: str
    name_close: str
    key_open: str
    key_close: str
    value_open: str
    value_close: str
    arguments_close: str
    # Whether each of its tags is a token of the family's tokenizer, as a
    # call's opening and close are in every family's, which grammars then
    # write as that token; otherwise they write the tags as text.
    tags_are_tokens: bool
    # The tags around the call, each a token of the family's tokenizer, the
    # first ChatFormat.call_open_id.
    open_tag: str = TOOL_CALL_OPEN
    close_tag: str = TOOL_CALL_CLOSE
    # Whether the arguments are one object, as Gemma 4's template writes
    # them, from name_close to arguments_close: keys bare, each followed by
    # key_close, strings between STRING_DELIMITER and other values as JSON,
    # separated by commas (output.read_object_arguments). The key and value
    # tags then mark nothing.
    object_arguments: bool = False

    @property
    def call_open(self):
        """The text a call opens with, up to its function's name."""
        return self.open_tag + self.name_open

    def function_opening(self, name):
        """What follows open_tag in a call of tool `name`, up to its
        arguments."""
        return f"{self.name_open}{name}{self.name_close}"

    @property
    def name_end(self):
        """The character a function's name ends at: the first of name_close,
        or where it has none, of the tags that follow the name, each of which
        opens with it."""
        return (self.name_close or self.key_open)[0]

    @property
    def argument_tags(self):
        """The tags that may follow an argument: the next one's opening, the
        arguments' close without the space its layout sets around it, and
        the call's close a model may write without the arguments'."""
        return tuple(
            tag
            for tag in (self.key_open, self.arguments_close.strip(), self.close_tag)
            if tag
        )

    @property
    def value_ends(self):
        """Where a value ends: at its close where a tag that may follow an
        argument follows it, so a value may hold the tags in any other
        order."""
        return tuple(self.value_close + tag for tag in self.argument_tags)


# Qwen3-Coder's XML, as Qwen's templates lay a call out: a tag around the
# function and around each parameter, on lines of their own.
QWEN_XML = ToolCallSyntax(
    name_open="\n<function=",
    name_close=">\n",
    key_open="<parameter=",
    key_close=">",
    value_open="\n",
    value_close="\n</parameter>\n",
    arguments_close="</function>\n",
    tags_are_tokens=False,
)
# GLM-4.7's argument tags, as Flint's template lays a call out: the function's
# name right after TOOL_CALL_OPEN, then a key tag and a value tag for each
# argument, with nothing between the tags, each tag one token.
GLM_ARGS = ToolCallSyntax(
    name_open="",
    name_close="",
    key_open="<arg_key>",
    key_close="</arg_key>",
    value_open="<arg_value>",
    value_close="</arg_value>",
    arguments_close="",
    tags_are_tokens=True,
)


# Gemma 4's call: call:, the function's name and the object of its arguments
# (ToolCallSyntax.object_arguments) between <|tool_call> and <tool_call|>,
# each of which is a token; its strings lie between STRING_DELIMITERs, a
# token too.
STRING_DELIMITER = '<|"|>'
GEMMA_CALLS = ToolCallSyntax(
    name_open="call:",
    name_close="{",
    key_open="",
    key_close=":",
    value_open="",
    value_close="",
    arguments_close="}",
    tags_are_tokens=False,
    open_tag="<|tool_call>",
    close_tag="<tool_call|>",
    object_arguments=True,
)


@dataclass(frozen=True, kw_only=True)
class ChatFormat:
    """What the server reads, writes and checks in a family's tokens."""

    # The model's vocabulary, the rows of its logits that a constraint's
    # masks cover: its target layout's vocabularySize, which may exceed its
    # tokenizer's.
    vocabulary: int
    # The engine's stop tokens (its target layout's stopTokens), each with the
    # text its tokenizer encodes as that token; the tokenizer's EOS is one.
    stop_tokens: tuple[tuple[str, int], ...]
    # The token of THINK_END, which closes the reasoning.
    think_end_id: int
    # The token of THINK_START where the model opens its reasoning itself, as
    # its first token, as a template without a thinking switch leaves it to
    # (Flint's); None where the generation prompt opens it, as Qwen's do by
    # the request's reasoning effort.
    think_start_id: int | None
    # The token of TOOL_CALL_OPEN.
    call_open_id: int
    call_syntax: ToolCallSyntax
    # The template's special token after which prompt tokenization reuses a
    # cached prompt's tokens (tokenization.PromptTokenizer).
    message_boundary: str
    # Whether a request turns the model's reasoning on and off: its reasoning
    # effort or enable_thinking opens the think block in the generation
    # prompt, or leaves it out (Qwen's), or tells the model it may open one
    # itself, an empty block closing it where it may not (Gemma 4's). Flint's
    # model decides each turn whether to reason, whatever the request says.
    reasoning_switch: bool = True
    # The text of the reasoning's opening and close, as the template writes
    # them: the model's opening of it begins with think_start_id, and its
    # close is think_end_id. A call's tags are call_syntax's.
    think_start: str = THINK_START
    think_end: str = THINK_END

    @property
    def stop_ids(self):
        return tuple(token for _text, token in self.stop_tokens)

    @property
    def calls_end_reasoning(self):
        """Whether a call's opening also ends the reasoning where a call may
        follow. A Qwen model may call a tool in the think block its
        generation prompt opened, without closing it; a model that opens its
        reasoning itself closes it before it calls one, so there a call's
        opening is reasoning, as Flint's own parser reads it."""
        return self.think_start_id is None


# The Qwen families' (Qwen3_8.hpp, Qwen3_6Moe.hpp, Qwen4Exp.hpp): a padded
# vocabulary, <|endoftext|> and the turn end <|im_end|> as stop tokens, and a
# generation prompt that opens the think block when the request thinks.
QWEN = ChatFormat(
    vocabulary=248320,
    stop_tokens=(("<|endoftext|>", 248044), ("<|im_end|>", 248046)),
    think_end_id=248069,
    think_start_id=None,
    call_open_id=248058,
    call_syntax=QWEN_XML,
    message_boundary="<|im_end|>",
)
# Flint's: a vocabulary its tokenizer fills, <|end_of_text|> and the role
# tokens <|user|>, <|observation|> and <|developer|> as stop tokens, and a
# generation prompt, <|assistant|> alone, that leaves reasoning to the model.
# Every chat prompt ends with the assistant's role token.
FLINT = ChatFormat(
    vocabulary=150144,
    stop_tokens=(
        ("<|end_of_text|>", 150001),
        ("<|user|>", 150003),
        ("<|observation|>", 150005),
        ("<|developer|>", 150018),
    ),
    think_end_id=150007,
    think_start_id=150006,
    call_open_id=150010,
    call_syntax=GLM_ARGS,
    message_boundary="<|assistant|>",
    reasoning_switch=False,
)
# Gemma 4's (Gemma4.hpp): a vocabulary its tokenizer fills, <turn|>, <eos>
# and <|tool_response>, which the model writes after its calls, as stop
# tokens; reasoning the model opens itself, <|channel>thought and a newline,
# where the request turns it on (enable_thinking writes <|think|> in the
# system turn), and closes with <channel|>; and calls of their own layout
# (GEMMA_CALLS).
GEMMA4 = ChatFormat(
    vocabulary=262144,
    stop_tokens=(("<turn|>", 106), ("<eos>", 1), ("<|tool_response>", 50)),
    think_end_id=101,
    think_start_id=100,
    call_open_id=48,
    call_syntax=GEMMA_CALLS,
    message_boundary="<turn|>",
    think_start="<|channel>thought\n",
    think_end="<channel|>",
)
