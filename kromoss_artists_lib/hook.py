"""Runtime wrappers that put artist vectors in front of Moss-Image's encoded prompt.

No Forge file is changed. Without an ``@`` in the prompt, Forge's own code runs untouched.
"""

import functools
import logging
from dataclasses import dataclass
from pathlib import Path

import torch

from kromoss_artists_lib import prompt, strength, table

log = logging.getLogger("kromoss_artists")


@dataclass
class State:
    enabled: bool = False
    mode: str = "concat"
    strength: float = 1.0
    path: Path | None = None

    def key(self) -> tuple:
        if not self.enabled or self.path is None:
            return ("off",)
        return (self.mode, self.strength, *table.signature(self.path))


STATE = State()


def _biases(artists: list[tuple[int, float]], artist_table, count: int) -> list[float]:
    """Attention bias of every prefix token."""
    if STATE.mode == "blend" and len(artists) > 1:
        # here the weights are the shares of the mix, only the overall strength is left
        return [strength.weight_to_bias(STATE.strength)] * count
    out = []
    for index, weight in artists:
        start, end = artist_table.spans[index]
        out += [strength.weight_to_bias(weight * STATE.strength)] * (end - start)
    return out


def _encode(original, engine, texts, images):
    if not STATE.enabled or not any("@" in t for t in texts):
        return original(engine, texts, images)
    if STATE.path is None or not STATE.path.is_file():
        log.warning('No artist table found - use "Download / update table" in Settings > Kromoss Artists. "@" tags are treated as plain text.')
        return original(engine, texts, images)

    artists = table.load(STATE.path)
    parsed = [prompt.parse(t, artists) for t in texts]
    negative = getattr(texts, "is_negative_prompt", False)

    for name in dict.fromkeys(n for p in parsed for n in p.unknown):
        log.warning(f'Unknown artist "{name}" stays in the prompt as plain text')
    if negative and any(p.artists for p in parsed):
        log.warning("Artists in the negative prompt are ignored")

    conds = original(engine, [p.text for p in parsed], images)
    if negative:
        return conds
    if len(conds) != len(parsed):
        raise RuntimeError(f"Kromoss Artists: expected {len(parsed)} encoded prompts, got {len(conds)} - Forge's Moss code has changed")

    out = []
    for cond, p in zip(conds, parsed):
        if p.artists and STATE.strength > 0:
            prefix = artists.prefix(p.artists, STATE.mode)
            prefix = strength.tag(prefix, _biases(p.artists, artists, len(prefix)))
            cond = torch.cat((prefix.to(cond), cond), dim=0)
        out.append(cond)

    for names in dict.fromkeys(tuple(artists.artists[i] + (f":{w:g}" if w != 1 else "") for i, w in p.artists) for p in parsed if p.artists):
        log.info(f"Artists ({STATE.mode}, strength {STATE.strength:g}): {', '.join(names)}")
    return out


def _wrap(owner, name: str, make):
    """Wrap a method once, also when scripts are reloaded."""
    current = getattr(owner, name)
    original = getattr(current, "_kromoss_original", current)
    wrapper = functools.wraps(original)(make(original))
    wrapper._kromoss_original = original
    setattr(owner, name, wrapper)


def install() -> bool:
    try:
        from backend.text_processing.moss_image_engine import Qwen359BEngine
    except ImportError:
        log.warning("This Forge Neo version has no Moss-Image support, extension is inactive")
        return False

    from modules.processing import StableDiffusionProcessing

    def make_call(original):
        def __call__(self, texts, images=()):
            return _encode(original, self, texts, list(images))

        return __call__

    def make_cached_params(original):
        # Forge reuses encoded prompts; changing the mode or table has to invalidate them
        def cached_params(self, *args, **kwargs):
            return (*original(self, *args, **kwargs), STATE.key())

        return cached_params

    _wrap(Qwen359BEngine, "__call__", make_call)
    _wrap(StableDiffusionProcessing, "cached_params", make_cached_params)
    strength.install(_wrap)
    return True
