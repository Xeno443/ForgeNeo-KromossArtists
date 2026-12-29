"""Artist strength: make the image model pay more or less attention to an artist vector.

Same math as ComfyUI's Moss-Image ``context_attention_bias``: a weight becomes a value that is added to the attention
scores of the artist token in the text embedder and in every block.

Forge only hands a plain tensor per prompt to the model, without room for extra values. So the vector of a weighted
artist is replaced by a tag (marker + number), which the model wrapper swaps for the real vector and its bias. This
keeps working when Forge batches, reorders or schedules prompts, and it doesn't change the prompt length.
"""

import functools

import torch

# small integers, exact in fp16 and bf16
MARKER = (101.0, -77.0, 53.0, -29.0)
BASE = 128

_entries: list[tuple[torch.Tensor, float]] = []
_numbers: dict[tuple, int] = {}
_bias: torch.Tensor | None = None  # [B, text tokens] while a model call with weighted artists is running


def weight_to_bias(weight: float) -> float:
    return 2.0 * (weight - 1.0)


def tag(vectors: torch.Tensor, biases: list[float]) -> torch.Tensor:
    """Replace every row that has a bias by its tag; rows without one stay as they are."""
    if not any(biases):
        return vectors
    out = vectors.clone()
    for i, bias in enumerate(biases):
        if not bias:
            continue
        key = (vectors[i].numpy().tobytes(), bias)
        if (number := _numbers.get(key)) is None:
            number = len(_entries)
            _entries.append((vectors[i].clone(), bias))
            _numbers[key] = number
        digits = (number % BASE, number // BASE % BASE, number // BASE**2)
        out[i] = 0
        out[i, : len(MARKER) + 3] = torch.tensor((*MARKER, *digits), dtype=out.dtype)
    return out


def untag(context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``[B, L, D]`` with tags -> real vectors and ``[B, L]`` bias (None if there are no tags)."""
    if not _entries:
        return context, None
    n = len(MARKER)
    found = (context[..., :n] == context.new_tensor(MARKER)).all(dim=-1)
    if not found.any():
        return context, None

    entries = [_entries[round(a) + round(b) * BASE + round(c) * BASE**2] for a, b, c in context[found][:, n : n + 3].tolist()]
    context = context.clone()
    context[found] = torch.stack([vector for vector, _ in entries]).to(context)
    bias = torch.zeros(found.shape, dtype=torch.float32, device=context.device)
    bias[found] = torch.tensor([b for _, b in entries], dtype=torch.float32, device=context.device)
    return context, bias


def make_forward(original):
    def forward(self, x, timestep, context, *args, **kwargs):
        global _bias
        context, bias = untag(context)
        if bias is None:
            return original(self, x, timestep, context, *args, **kwargs)
        previous, _bias = _bias, bias
        try:
            return original(self, x, timestep, context, *args, **kwargs)
        finally:
            _bias = previous

    return forward


def make_preprocess_refs(original):
    """Reference images are encoded on their own, without any text to weight."""

    def preprocess_refs(self, *args, **kwargs):
        global _bias
        previous, _bias = _bias, None
        try:
            return original(self, *args, **kwargs)
        finally:
            _bias = previous

    return preprocess_refs


def make_text_embedder(original):
    """The text embedder sees only text; everywhere else the text comes after the image tokens."""

    def forward(self, *args, **kwargs):
        global _bias
        if _bias is None:
            return original(self, *args, **kwargs)
        previous = _bias
        _bias = _TextOnly(previous)
        try:
            return original(self, *args, **kwargs)
        finally:
            _bias = previous

    return forward


class _TextOnly:
    def __init__(self, bias: torch.Tensor):
        self.bias = bias


def make_attention(original, image_tokens):
    from backend.attention import attention_pytorch

    @functools.wraps(original)
    def attention_function(q, k, v, heads, *args, **kwargs):
        if _bias is None:
            return original(q, k, v, heads, *args, **kwargs)
        if isinstance(_bias, _TextOnly):
            mask = _bias.bias
        else:
            # image tokens in front and reference tokens behind the text stay neutral
            before = image_tokens()
            after = k.shape[1] - before - _bias.shape[1]
            mask = torch.nn.functional.pad(_bias, (before, after))
        # not every attention backend accepts such a mask, PyTorch's does
        return attention_pytorch(q, k, v, heads, mask=mask[:, None, None].to(q.dtype), **kwargs)

    return attention_function


def install(wrap) -> None:
    from backend.nn import moss_image as moss

    size = [0]

    def remember_size(original):
        inner = make_forward(original)

        def forward(self, x, *args, **kwargs):
            size[0] = x.shape[-2] * x.shape[-1]
            return inner(self, x, *args, **kwargs)

        return forward

    wrap(moss.MOSSImage, "forward", remember_size)
    wrap(moss.MOSSImage, "preprocess_refs", make_preprocess_refs)
    wrap(moss.TextEmbedder, "forward", make_text_embedder)
    wrap(moss, "attention_function", lambda original: make_attention(original, lambda: size[0]))
