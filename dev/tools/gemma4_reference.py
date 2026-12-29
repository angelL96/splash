#!/usr/bin/env python3
"""fp32 reference forward of Gemma 4 12B and 26B-A4B, read from a GGUF.

This is the executable specification a Gemma 4 target would be graded
against, as dev/tools/flint_reference.py is Flint's. It reads a GGUF of the
``gemma4`` architecture with gguf-py, which also dequantizes its tensors, and
runs the forward pass of transformers' Gemma4UnifiedTextModel
(models/gemma4_unified/modeling_gemma4_unified.py) entirely in numpy fp32, one
layer at a time, so that it never holds more than one layer's weights:

- the token table's rows scaled by sqrt(hidden), in fp32 as llama.cpp scales
  them (transformers rounds the scale to the weights' dtype: 62.0 in bf16);
- sandwich-normed layers: RMSNorm ``x * rsqrt(mean(x^2) + eps) * w``, with no
  ``1 + w`` offset, before and after both the attention and the FFN, the
  residual added after the post-norm, and the layer's whole output then
  multiplied by its scalar (``layer_output_scale``);
- two kinds of attention layer (``sliding_window_pattern``), both of 16 query
  heads, scaled by 1 (the q and k norms take the place of 1/sqrt(dim)):
  - a sliding layer: 8 KV heads of 256, rotated whole (NeoX half-split pairs,
    ``rope.freq_base_swa``), attending the 1024 (``sliding_window``) keys
    ending at its row, its own included;
  - a full layer: 1 KV head of 512 (2 in 26B-A4B) whose values are its keys' projection
    (no ``attn_v``: transformers' attention_k_eq_v), rotated by
    ``rope.freq_base`` with llama.cpp's frequency factors (``rope_freqs``),
    which turn only the leading pairs (transformers' proportional RoPE, a
    quarter of the head) and leave the rest unrotated, attending every key up
    to its row;
  each head's q and k RMS-normed by one weight the heads share, and its v
  RMS-normed with no weight, before rotation; query head h reads KV head
  h // (16 / KV heads);
- a dense GeGLU FFN: GELU (tanh approximation) of the gate times the up
  projection; in a model with experts (26B-A4B) every layer adds a mixture of
  them beside it, from the residual the FFN reads:
  - the router RMS-norms the residual with no weight, scales it by its own
    weight (``ffn_gate_inp.scale``) and 1/sqrt(hidden), and takes the
    softmax of its projection; the top ``expert_used_count`` probabilities,
    renormalized to sum to 1, each times its expert's scalar
    (``ffn_down_exps.scale``), weigh the experts;
  - each expert is a GeGLU of the residual normed by ``pre_ffw_norm_2``, its
    gate and up the halves of ``ffn_gate_up_exps``;
  - the dense FFN's output normed by ``post_ffw_norm_1`` and the experts' sum
    normed by ``post_ffw_norm_2`` are added before the FFN's post-norm;
- the final norm, the head tied to the token table, and the logits
  soft-capped as ``30 * tanh(logits / 30)`` (``final_logit_softcapping``).

The geometry comes from the GGUF's ``gemma4.*`` keys, so a small synthetic
Gemma 4 GGUF runs as the real one does. Gemma 4's per-layer inputs, shared KV
layers (its E2B and E4B models) are refused.

    python dev/tools/gemma4_reference.py MODEL.gguf TOKENS OUT_DIR

TOKENS is a .npy array or a text file of whitespace-separated token ids, as
the model's tokenizer and chat template give them. OUT_DIR receives:

- tokens.npy (uint32), and logits.npy, fp32 [tokens, vocabulary]: the
  soft-capped logits after each prefix of the tokens, the last after all of
  them;
- residual_norms.npy, fp32 [layers, 2, tokens]: the L2 norm of each row of
  the residual stream after each layer's attention (0) and of the layer's
  output, after its FFN and scalar (1);
- residuals.npy, fp32 [layers named, 2, tokens, hidden]: those rows of the
  layers --residual-layers names. A layer's output rows (1) are what a
  DFlash2 draft's target_layer_ids capture;
- sequences.txt, records.txt and logits.f32: the logits after --records
  prefixes spread over the tokens, the longest included, as a logits dump
  that ``dev/benchmarks/logit_compare.py`` compares with another engine's;
- reference.json: the GGUF, its layout and what was dumped.

needs gguf-py (pip install gguf, or llama.cpp's gguf-py/); its outputs are
reference data, not fixtures.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path

import gguf
import numpy as np

ARCHITECTURE = "gemma4"
# Query rows per attention block, which bounds its scores to heads x
# ATTENTION_ROWS x keys values.
ATTENTION_ROWS = 256
# Token table rows dequantized at once for the tied head.
HEAD_ROWS = 16384
# A GeGLU's projections, as their GGUF names spell them.
GLU = ("gate", "up", "down")


@dataclass(frozen=True)
class Gemma4Layout:
    """The model's geometry, as the GGUF's gemma4.* keys give it."""

    layers: int
    hidden: int
    vocabulary: int
    heads: int
    # Each layer's KV heads: a sliding layer's 8, a full layer's 1 or 2.
    kv_heads: tuple[int, ...]
    # The head dimension of a full layer and of a sliding one.
    head_dim: int
    head_dim_sliding: int
    intermediate: int
    # Experts per layer (0 without), those each row uses, and their width.
    experts: int
    experts_used: int
    expert_intermediate: int
    # The keys a sliding layer's row attends, its own included.
    window: int
    sliding: tuple[bool, ...]
    rope_theta: float
    rope_theta_sliding: float
    norm_eps: float
    softcap: float


class Gemma4Model:
    """A Gemma 4 GGUF's layout and its tensors, each dequantized to fp32 as it
    is read."""

    def __init__(self, path: Path):
        self.path = path
        self.reader = gguf.GGUFReader(path)
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        self.layout = self.read_layout()

    def value(self, key, default=None):
        field = self.reader.get_field(key)
        if field is None:
            if default is None:
                raise ValueError(f"{self.path} lacks {key}")
            return default
        return field.contents()

    def read_layout(self) -> Gemma4Layout:
        if (architecture := self.value("general.architecture")) != ARCHITECTURE:
            raise ValueError(
                f"{self.path} is a {architecture} GGUF, not {ARCHITECTURE}"
            )

        def key(name, default=None):
            return self.value(f"{ARCHITECTURE}.{name}", default)

        layers = key("block_count")
        head_dim, head_dim_sliding = (
            key("attention.key_length"),
            key("attention.key_length_swa"),
        )
        # What the forward pass implements, which 12B and 26B-A4B have.
        if (
            key("attention.value_length") != head_dim
            or key("attention.value_length_swa") != head_dim_sliding
        ):
            raise ValueError("Gemma 4's keys and values have one head dimension")
        if (
            key("rope.dimension_count", head_dim) != head_dim
            or key("rope.dimension_count_swa", head_dim_sliding) != head_dim_sliding
        ):
            raise ValueError(
                "Gemma 4 rotates over the whole head, its factors choosing the pairs"
            )
        if key("attention.shared_kv_layers", 0) or key(
            "embedding_length_per_layer_input", 0
        ):
            raise ValueError(
                "shared KV layers and per-layer inputs are not implemented"
            )
        experts = key("expert_count", 0)
        if experts and "blk.0.ffn_gate_up_exps.weight" not in self.tensors:
            raise ValueError("Gemma 4's experts are read as one gate_up tensor")
        if "output.weight" in self.tensors:
            raise ValueError("Gemma 4's head is its token table")
        sliding = tuple(
            bool(value) for value in key("attention.sliding_window_pattern")
        )
        kv_heads = key("attention.head_count_kv")
        kv_heads = (
            tuple(kv_heads) if isinstance(kv_heads, list) else (kv_heads,) * layers
        )
        if len(sliding) != layers or len(kv_heads) != layers:
            raise ValueError("Gemma 4's layer patterns name every layer")
        heads = key("attention.head_count")
        if any(heads % count for count in kv_heads):
            raise ValueError("Gemma 4's query heads are whole groups of its KV heads")
        return Gemma4Layout(
            layers=layers,
            hidden=key("embedding_length"),
            vocabulary=int(self.tensors["token_embd.weight"].shape[1]),
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            head_dim_sliding=head_dim_sliding,
            intermediate=key("feed_forward_length"),
            experts=experts,
            experts_used=key("expert_used_count", 0) if experts else 0,
            expert_intermediate=key("expert_feed_forward_length", 0) if experts else 0,
            window=key("attention.sliding_window"),
            sliding=sliding,
            rope_theta=key("rope.freq_base"),
            rope_theta_sliding=key("rope.freq_base_swa"),
            norm_eps=key("attention.layer_norm_rms_epsilon"),
            softcap=key("final_logit_softcapping"),
        )

    def has(self, name: str) -> bool:
        return name in self.tensors

    def tensor(self, name: str, rows=None) -> np.ndarray:
        """A tensor's fp32 values, row-major in the reverse of the GGUF's
        dimensions, or those of the given indices of its outermost one: the
        token table's rows, or an expert's matrix."""
        tensor = self.tensors.get(name)
        if tensor is None:
            raise ValueError(f"{self.path} lacks {name}")
        data = tensor.data if rows is None else tensor.data[rows]
        return np.asarray(gguf.dequantize(data, tensor.tensor_type), dtype=np.float32)

    def weight(self, layer: int, name: str, rows=None) -> np.ndarray:
        return self.tensor(f"blk.{layer}.{name}.weight", rows)


def rms_norm(x: np.ndarray, weight, eps: float) -> np.ndarray:
    normed = x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))
    return normed if weight is None else normed * weight


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def geglu(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray):
    return (gelu_tanh(x @ gate.T) * (x @ up.T)) @ down.T


def mixture(model: Gemma4Model, layer: int, x: np.ndarray) -> np.ndarray:
    """The layer's mixture of experts over the residual rows x, normed by
    post_ffw_norm_2."""
    layout = model.layout
    eps, width = layout.norm_eps, layout.expert_intermediate
    routed = rms_norm(x, model.tensor(f"blk.{layer}.ffn_gate_inp.scale"), eps)
    scores = (routed / np.float32(np.sqrt(layout.hidden))) @ model.weight(
        layer, "ffn_gate_inp"
    ).T
    probabilities = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    # Each row's experts, most probable first, and their weights.
    chosen = np.argsort(-probabilities, axis=-1, kind="stable")[
        :, : layout.experts_used
    ]
    weights = np.take_along_axis(probabilities, chosen, axis=-1)
    weights /= weights.sum(axis=-1, keepdims=True)
    weights *= model.tensor(f"blk.{layer}.ffn_down_exps.scale")[chosen]
    normed = rms_norm(x, model.weight(layer, "pre_ffw_norm_2"), eps)
    mixed = np.zeros_like(x)
    for expert in np.unique(chosen):
        rows, slot = np.nonzero(chosen == expert)
        gate_up = model.weight(layer, "ffn_gate_up_exps", int(expert))
        down = model.weight(layer, "ffn_down_exps", int(expert))
        out = geglu(normed[rows], gate_up[:width], gate_up[width:], down)
        mixed[rows] += weights[rows, slot, None] * out
    return rms_norm(mixed, model.weight(layer, "post_ffw_norm_2"), eps)


def rotary_table(count: int, head_dim: int, theta: float, factors=None):
    """cos and sin, [count, 1, head_dim / 2], of the angle NeoX rotation turns
    position p's dimension pair (i, i + head_dim / 2) by,
    p * theta^(-2i / head_dim) / factors[i], computed in float64. A pair
    whose factor is large (llama.cpp's encoding of proportional RoPE) turns by
    nothing."""
    frequencies = theta ** (-np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    if factors is not None:
        frequencies = frequencies / np.asarray(factors, dtype=np.float64)
    angles = np.arange(count, dtype=np.float64)[:, None, None] * frequencies
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def rotate(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return np.concatenate([first * cos - second * sin, second * cos + first * sin], -1)


def attention(model: Gemma4Model, layer: int, x: np.ndarray, tables) -> np.ndarray:
    """Layer's attention output for the normed rows x."""
    layout = model.layout
    sliding = layout.sliding[layer]
    count, kv_heads = x.shape[0], layout.kv_heads[layer]
    dim = layout.head_dim_sliding if sliding else layout.head_dim
    group = layout.heads // kv_heads
    queries = (x @ model.weight(layer, "attn_q").T).reshape(count, layout.heads, dim)
    projected = (x @ model.weight(layer, "attn_k").T).reshape(count, kv_heads, dim)
    # A full layer's values are its keys' projection, before the k norm.
    values = (
        (x @ model.weight(layer, "attn_v").T).reshape(count, kv_heads, dim)
        if model.has(f"blk.{layer}.attn_v.weight")
        else projected
    )
    queries = rms_norm(queries, model.weight(layer, "attn_q_norm"), layout.norm_eps)
    keys = rms_norm(projected, model.weight(layer, "attn_k_norm"), layout.norm_eps)
    values = rms_norm(values, None, layout.norm_eps)
    table = tables[sliding]
    queries, keys = rotate(queries, *table), rotate(keys, *table)
    span = layout.window if sliding else count
    context = np.empty((count, layout.heads, dim), np.float32)
    for start in range(0, count, ATTENTION_ROWS):
        stop = min(start + ATTENTION_ROWS, count)
        first = max(0, start - span + 1)
        rows = np.arange(start, stop)[:, None]
        columns = np.arange(first, stop)[None, :]
        visible = (columns <= rows) & (columns > rows - span)
        block = queries[start:stop].reshape(stop - start, kv_heads, group, dim)
        block_keys = keys[first:stop].transpose(1, 2, 0)[:, None]
        # [KV head, query head of its group, row, key], scaled by 1.
        scores = np.where(visible, block.transpose(1, 2, 0, 3) @ block_keys, -np.inf)
        weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        mixed = weights @ values[first:stop].transpose(1, 0, 2)[:, None]
        context[start:stop] = mixed.transpose(2, 0, 1, 3).reshape(
            stop - start, layout.heads, dim
        )
    return context.reshape(count, -1) @ model.weight(layer, "attn_output").T


def head(model: Gemma4Model, x: np.ndarray) -> np.ndarray:
    """The soft-capped logits of the final rows x, through the token table."""
    layout = model.layout
    normed = rms_norm(x, model.tensor("output_norm.weight"), layout.norm_eps)
    logits = np.empty((x.shape[0], layout.vocabulary), np.float32)
    for start in range(0, layout.vocabulary, HEAD_ROWS):
        rows = slice(start, min(start + HEAD_ROWS, layout.vocabulary))
        logits[:, rows] = normed @ model.tensor("token_embd.weight", rows).T
    return layout.softcap * np.tanh(logits / layout.softcap)


@dataclass
class Forward:
    """What one forward pass over a token sequence dumps (see the module's
    description of OUT_DIR)."""

    logits: np.ndarray
    residual_norms: np.ndarray
    residuals: np.ndarray


def forward(model: Gemma4Model, tokens: np.ndarray, residual_layers=()) -> Forward:
    """The forward pass over tokens, keeping the residual rows of
    residual_layers."""
    layout, count = model.layout, len(tokens)
    residual_layers = list(residual_layers)
    if not count or tokens.min() < 0 or tokens.max() >= layout.vocabulary:
        raise ValueError(f"tokens must be 1 or more ids below {layout.vocabulary}")
    if any(not 0 <= layer < layout.layers for layer in residual_layers):
        raise ValueError(f"residual layers must be below {layout.layers}")
    norms = np.empty((layout.layers, 2, count), np.float32)
    residuals = np.empty((len(residual_layers), 2, count, layout.hidden), np.float32)
    factors = (
        model.tensor("rope_freqs.weight") if model.has("rope_freqs.weight") else None
    )
    # By whether the layer slides.
    tables = {
        False: rotary_table(count, layout.head_dim, layout.rope_theta, factors),
        True: rotary_table(count, layout.head_dim_sliding, layout.rope_theta_sliding),
    }
    hidden = model.tensor("token_embd.weight", tokens) * np.float32(
        np.sqrt(layout.hidden)
    )
    for layer in range(layout.layers):
        started = time.monotonic()
        normed = rms_norm(hidden, model.weight(layer, "attn_norm"), layout.norm_eps)
        mixed = attention(model, layer, normed, tables)
        hidden = hidden + rms_norm(
            mixed, model.weight(layer, "post_attention_norm"), layout.norm_eps
        )
        stages = [hidden]
        normed = rms_norm(hidden, model.weight(layer, "ffn_norm"), layout.norm_eps)
        ffn = geglu(normed, *(model.weight(layer, f"ffn_{name}") for name in GLU))
        if layout.experts:
            ffn = rms_norm(
                ffn, model.weight(layer, "post_ffw_norm_1"), layout.norm_eps
            ) + mixture(model, layer, stages[0])
        hidden = hidden + rms_norm(
            ffn, model.weight(layer, "post_ffw_norm"), layout.norm_eps
        )
        if model.has(f"blk.{layer}.layer_output_scale.weight"):
            hidden = hidden * model.weight(layer, "layer_output_scale")
        stages.append(hidden)
        for stage, rows in enumerate(stages):
            norms[layer, stage] = np.linalg.norm(rows, axis=-1)
            if layer in residual_layers:
                residuals[residual_layers.index(layer), stage] = rows
        print(
            f"layer {layer}: {time.monotonic() - started:.1f} s",
            file=sys.stderr,
            flush=True,
        )
    return Forward(head(model, hidden), norms, residuals)


def record_prefixes(count: int, records: int) -> list[int]:
    """Up to records prefix lengths spread evenly over 1 to count - 1, the
    longest included: the proper prefixes a logits dump scores."""
    if count < 2 or records < 1:
        return []
    spread = np.linspace(1, count - 1, min(records, count - 1))
    return sorted({int(length) for length in spread.round()})


def read_tokens(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.int64).reshape(-1)
    return np.array(path.read_text().split(), dtype=np.int64)


def write_reference(
    path: Path,
    tokens: np.ndarray,
    out: Path,
    residual_layers=(),
    records: int = 16,
) -> None:
    started = time.monotonic()
    model = Gemma4Model(path)
    result = forward(model, tokens, residual_layers)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tokens.npy", tokens.astype(np.uint32))
    np.save(out / "logits.npy", result.logits)
    np.save(out / "residual_norms.npy", result.residual_norms)
    np.save(out / "residuals.npy", result.residuals)
    prefixes = record_prefixes(len(tokens), records)
    if prefixes:
        (out / "sequences.txt").write_text(" ".join(map(str, tokens)) + "\n")
        (out / "records.txt").write_text("".join(f"0 {n}\n" for n in prefixes))
        rows = result.logits[[length - 1 for length in prefixes]]
        rows.astype("<f4").tofile(out / "logits.f32")
    description = {
        "gguf": str(path.absolute()),
        "gguf_bytes": path.stat().st_size,
        "gguf_py": metadata.version("gguf"),
        "layout": asdict(model.layout),
        "tokens": len(tokens),
        "residual_layers": list(residual_layers),
        "records": prefixes,
        "seconds": round(time.monotonic() - started, 1),
    }
    (out / "reference.json").write_text(json.dumps(description, indent=2) + "\n")
    print(
        f"wrote the reference of {len(tokens)} tokens to {out} in "
        f"{description['seconds']} s; the next token is "
        f"{int(result.logits[-1].argmax())}"
    )


def layer_list(text: str) -> list[int]:
    return [int(layer) for layer in text.split(",") if layer]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--residual-layers",
        type=layer_list,
        default=[],
        help="comma-separated layers whose residual rows to dump",
    )
    parser.add_argument(
        "--records", type=int, default=16, help="prefixes in the logits dump"
    )
    args = parser.parse_args()
    write_reference(
        args.model,
        read_tokens(args.tokens),
        args.output,
        args.residual_layers,
        args.records,
    )
