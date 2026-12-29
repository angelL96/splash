"""Gemma 4's GGUFs (general.architecture gemma4): the configuration,
tokenizer and tensor screen the installer derives from a header like the
gemma-4-12b-it UD-Q4_K_XL GGUF of unsloth. Its scalar metadata, its tensor
table and its chat template are fixtures
(dev/tests/fixtures/model-configs/gemma-4-12b,
chat_templates/gemma4.jinja)."""

import json
import re
import tempfile
import unittest
from pathlib import Path

from transformers import AutoTokenizer

from dev.tests import fixture_files
from dev.tests.installer_fixtures import (
    BYTE,
    CONFIGS,
    CONTROL,
    GGML,
    NORMAL,
    USER_DEFINED,
)
from install import families, gguf, models
from server import constraints
from server.chat_format import GEMMA4
from server.chat_templates import ChatTemplates
from server.tokenization import PromptTokenizer

FIXTURES = CONFIGS / "gemma-4-12b"
MOE_FIXTURES = CONFIGS / "gemma-4-26b-a4b"
TEMPLATE = (CONFIGS.parent / "chat_templates/gemma4.jinja").read_text()
LAYERS = 48
# Every sixth layer attends every earlier token with one KV head; the others
# slide with eight.
SLIDING = [layer % 6 != 5 for layer in range(LAYERS)]
KV_HEADS = [8 if slides else 1 for slides in SLIDING]
# Gemma 4's added tokens at their IDs: control tokens, special, and the tags
# its template writes in text, user-defined and not special.
ADDED = {
    0: ("<pad>", CONTROL),
    2: ("<bos>", CONTROL),
    3: ("<unk>", CONTROL),
    4: ("<mask>", CONTROL),
    46: ("<|tool>", CONTROL),
    47: ("<tool|>", CONTROL),
    48: ("<|tool_call>", USER_DEFINED),
    49: ("<tool_call|>", USER_DEFINED),
    50: ("<|tool_response>", USER_DEFINED),
    51: ("<tool_response|>", USER_DEFINED),
    52: ('<|"|>', USER_DEFINED),
    98: ("<|think|>", CONTROL),
    100: ("<|channel>", USER_DEFINED),
    101: ("<channel|>", USER_DEFINED),
    105: ("<|turn>", CONTROL),
    106: ("<turn|>", CONTROL),
}
# Its byte tokens, which its BPE falls back to, and a few pieces of text with
# the merges that make them.
FIRST_BYTE = 238
PIECES = {500: "▁", 501: "a", 502: "b", 503: "ab", 504: "▁ab"}
MERGES = ["a b", "▁ ab"]


def vocabulary():
    """Gemma 4's 262144 tokens: its added tokens, <eos> (a normal token in
    the header), its byte tokens and PIECES at their IDs, and others."""
    tokens = [f"[base{index}]" for index in range(262144)]
    types = [NORMAL] * len(tokens)
    tokens[1] = "<eos>"
    for index, (text, kind) in ADDED.items():
        tokens[index], types[index] = text, kind
    for byte in range(256):
        tokens[FIRST_BYTE + byte] = f"<0x{byte:02X}>"
        types[FIRST_BYTE + byte] = BYTE
    for index, text in PIECES.items():
        tokens[index] = text
    return tokens, types


def header_values(fixtures=FIXTURES, sliding=SLIDING, kv_heads=KV_HEADS):
    """The header's metadata: the scalars of the fixture, its layer arrays,
    which scalar_metadata leaves out, and a tokenizer of Gemma 4's IDs."""
    typed = json.loads((fixtures / "gguf-metadata.json").read_text())
    tokens, types = vocabulary()
    return (
        typed["unsigned"]
        | typed["float"]
        | typed["string"]
        | {
            "gemma4.attention.sliding_window_pattern": sliding,
            "gemma4.attention.head_count_kv": kv_heads,
            "tokenizer.ggml.model": "gemma4",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.merges": MERGES,
            "tokenizer.ggml.bos_token_id": 2,
            "tokenizer.ggml.eos_token_id": 106,
            "tokenizer.ggml.unknown_token_id": 3,
            "tokenizer.ggml.padding_token_id": 0,
            "tokenizer.ggml.add_bos_token": True,
            "tokenizer.chat_template": TEMPLATE,
        }
    )


def tensor_table(fixtures=FIXTURES):
    """The real file's tensors: name, extents and type, in its order."""
    return [
        (name, extents, GGML[kind])
        for name, (kind, extents) in json.loads(
            (fixtures / "gguf-tensors.json").read_text()
        ).items()
    ]


def moe_header_values():
    """26B-A4B's header: 30 layers, every sixth global with two KV heads."""
    sliding = [layer % 6 != 5 for layer in range(30)]
    return header_values(
        MOE_FIXTURES, sliding, [8 if slides else 2 for slides in sliding]
    )


class Gemma4GgufTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def metadata(self, values=None, tensors=()):
        path = fixture_files.write_gguf(
            self.root / "gemma4.gguf",
            header_values() if values is None else values,
            [(name, extents, kind, b"") for name, extents, kind in tensors],
        )
        return gguf.Metadata(path, tensors=True)

    def tokenizer(self, values=None):
        files = gguf.tokenizer_files(self.metadata(values))
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        tokenizer = AutoTokenizer.from_pretrained(
            self.root / "tokenizer", local_files_only=True
        )
        return tokenizer, files

    def test_the_derived_config_is_the_engine_s(self):
        # Flat, the sizes of the engine's layout, whose attention is its
        # global layers': one KV head of 512 dimensions.
        config = gguf.model_config(self.metadata())
        self.assertEqual(config, json.loads((FIXTURES / "config.json").read_text()))
        self.assertEqual(config["num_key_value_heads"], 1)

    def test_kv_heads_the_config_cannot_state_are_refused(self):
        for key, value, reason in (
            ("gemma4.attention.head_count_kv", KV_HEADS[:-1], "head_count_kv"),
            # Global layers of other counts: the config has none to state.
            (
                "gemma4.attention.head_count_kv",
                KV_HEADS[:11] + [2] + KV_HEADS[12:],
                "head_count_kv",
            ),
            ("gemma4.attention.head_count_kv", [0] * LAYERS, "head_count_kv"),
            ("gemma4.attention.head_count_kv", None, "head_count_kv"),
            (
                "gemma4.attention.sliding_window_pattern",
                SLIDING[:-1],
                "sliding_window_pattern",
            ),
        ):
            with self.subTest(key=key, value=value):
                values = header_values()
                if value is None:
                    del values[key]
                else:
                    values[key] = value
                with self.assertRaisesRegex(models.ModelError, reason):
                    gguf.model_config(self.metadata(values))

    def test_the_derived_tokenizer_is_gemma_s_and_its_format_s(self):
        tokenizer, files = self.tokenizer()
        backend = json.loads(files["tokenizer/tokenizer.json"])
        # Spaces become U+2581 before a BPE that falls back to bytes, as the
        # release's tokenizer.json has it.
        self.assertEqual(backend["normalizer"]["type"], "Replace")
        self.assertTrue(backend["model"]["byte_fallback"])
        self.assertEqual(backend["model"]["unk_token"], "<unk>")
        self.assertEqual(tokenizer.encode(" ab", add_special_tokens=False), [504])
        self.assertEqual(tokenizer.encode("ab", add_special_tokens=False), [503])
        # A character without a piece is its UTF-8 bytes, and decodes back.
        ids = tokenizer.encode("é", add_special_tokens=False)
        self.assertEqual(ids, [FIRST_BYTE + 0xC3, FIRST_BYTE + 0xA9])
        self.assertEqual(tokenizer.decode(ids), "é")
        self.assertEqual(tokenizer.decode([504, 501]), " aba")
        # No BOS of its own: the chat template writes it.
        self.assertEqual(tokenizer.encode("ab"), [503])
        # Control tokens and <eos> are special; the tags its template writes
        # are text the server reads.
        self.assertEqual(
            tokenizer.decode([100, 504, 101, 106, 1], skip_special_tokens=True),
            "<|channel> ab<channel|>",
        )
        self.assertEqual(
            (tokenizer.bos_token, tokenizer.eos_token, tokenizer.pad_token),
            ("<bos>", "<turn|>", "<pad>"),
        )
        # The server reads it in Gemma 4's chat format and serves its template
        # unchanged. It tokenizes each prompt whole: the prompt tokenizer
        # reuses tokens at boundaries of byte-level pipelines alone.
        constraints.validate_tokenizer(tokenizer, GEMMA4)
        self.assertFalse(PromptTokenizer(tokenizer, GEMMA4.message_boundary).enabled)
        self.assertEqual(files["tokenizer/chat_template.jinja"].decode(), TEMPLATE)
        # Its generation prompt opens the model's turn, and closes an empty
        # think block where the request does not think; after a tool result
        # the model's turn goes on.
        template = ChatTemplates(tokenizer).select(None)
        self.assertEqual(
            {text for text, _ in template.generation_prompts.values()},
            {"<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>"},
        )
        self.assertTrue(template.continues_after_tools)

    def test_automatic_tokens_the_template_does_not_write_are_refused(self):
        for key, value in (
            ("tokenizer.chat_template", TEMPLATE.replace("bos_token", "'<bos>'")),
            ("tokenizer.ggml.add_eos_token", True),
        ):
            with self.subTest(key=key):
                values = header_values() | {key: value}
                with self.assertRaisesRegex(models.ModelError, "BOS/EOS"):
                    gguf.tokenizer_files(self.metadata(values))

    def test_a_vocabulary_without_its_byte_tokens_is_refused(self):
        values = header_values()
        values["tokenizer.ggml.token_type"] = list(values["tokenizer.ggml.token_type"])
        values["tokenizer.ggml.token_type"][FIRST_BYTE] = NORMAL
        with self.assertRaisesRegex(models.ModelError, "byte tokens"):
            gguf.tokenizer_files(self.metadata(values))

    def test_the_screen_reads_every_tensor_of_the_real_file(self):
        table = tensor_table()
        metadata = self.metadata(tensors=table)
        gguf.require_loadable(metadata)
        loaded = gguf.loaded_tensors(metadata)
        self.assertEqual(set(loaded), {name for name, _, _ in table})
        # A sliding layer reads its values' projection; a global layer's
        # values are its keys'.
        self.assertIn("blk.0.attn_v.weight", loaded)
        self.assertNotIn("blk.5.attn_v.weight", loaded)
        self.assertEqual(loaded["rope_freqs.weight"], {"F32"})
        self.assertNotIn("output.weight", loaded)

    def test_the_screen_refuses_what_the_loader_does_not_read(self):
        missing = [
            entry
            for entry in tensor_table()
            if entry[0] != "blk.3.post_ffw_norm.weight"
        ]
        with self.assertRaisesRegex(
            models.ModelError, re.escape("post_ffw_norm.weight missing (1 tensor)")
        ):
            gguf.require_loadable(self.metadata(tensors=missing))

    def test_its_family_serves_text_in_its_format(self):
        family = families.named("Gemma-4-12B")
        self.assertEqual(family.chat_format, GEMMA4)
        self.assertFalse(family.vision)
        self.assertEqual(family.draft_repo, "z-lab/gemma4-12B-it-DFlash")

    def test_26b_a4b_derives_its_config_and_counts_its_experts(self):
        metadata = self.metadata(moe_header_values())
        self.assertTrue(gguf.has_experts(metadata, "gemma4"))
        self.assertFalse(gguf.has_experts(self.metadata(), "gemma4"))
        self.assertEqual(
            gguf.model_config(metadata),
            json.loads((MOE_FIXTURES / "config.json").read_text()),
        )

    def test_the_screen_reads_every_tensor_of_the_real_26b_a4b_file(self):
        table = tensor_table(MOE_FIXTURES)
        metadata = self.metadata(moe_header_values(), table)
        gguf.require_loadable(metadata)
        loaded = gguf.loaded_tensors(metadata)
        self.assertEqual(set(loaded), {name for name, _, _ in table})
        # The dense FFN runs beside the experts, whose gate and up are fused.
        self.assertIn("blk.0.ffn_gate.weight", loaded)
        self.assertIn("blk.0.ffn_gate_up_exps.weight", loaded)
        self.assertNotIn("blk.0.ffn_gate_exps.weight", loaded)

    def test_a_scale_the_target_does_not_read_is_refused(self):
        table = tensor_table(MOE_FIXTURES)
        table.append(("blk.0.ffn_gate.scale", [1], GGML["F32"]))
        with self.assertRaisesRegex(
            models.ModelError, re.escape("ffn_gate.scale beside Q8_0")
        ):
            gguf.require_loadable(self.metadata(moe_header_values(), table))

    def test_a_26b_a4b_file_without_its_scalars_is_refused(self):
        table = [
            entry
            for entry in tensor_table(MOE_FIXTURES)
            if entry[0] != "blk.3.ffn_down_exps.scale"
        ]
        with self.assertRaisesRegex(
            models.ModelError, re.escape("ffn_down_exps.scale missing (1 tensor)")
        ):
            gguf.require_loadable(self.metadata(moe_header_values(), table))

    def test_26b_a4b_has_its_draft_and_format(self):
        family = families.named("Gemma-4-26B-A4B")
        self.assertEqual(family.chat_format, GEMMA4)
        self.assertFalse(family.vision)
        self.assertEqual(family.draft_repo, "z-lab/gemma-4-26B-A4B-it-DFlash")


if __name__ == "__main__":
    unittest.main()
