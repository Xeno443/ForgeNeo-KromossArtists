# Kromoss Artists for Forge Neo

Use the [Kromoss artist embeddings](https://huggingface.co/lodestones/kromoss-artist-embeddings) in
[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) by typing `@artist` in the prompt.

**Version 0.1** - an early version that hasn't been tested much yet.

## Requirements

- A Forge Neo version with Moss-Image support
- A [Kromoss](https://huggingface.co/lodestones/Kromoss) checkpoint, the Qwen3.5-9B text encoder and the FLUX.2 VAE.
  The embeddings were trained on Kromoss; other Moss-Image checkpoints may respond poorly.
- The artist table (about 230 MB): click **Download / update table** in the **Kromoss Artists** panel, or put
  `artist_embeddings_nolora.safetensors` into `models/artist_embeddings`.

## Usage

```
@wlop, a girl on a beach
@wlop, @yuumei, a girl on a beach
[@wlop:@yuumei:0.5], a girl on a beach
```

- Separate artists with commas. Upper/lower case and `_` instead of spaces don't matter.
- The tag is taken out of the text, so in a sentence like `a picture by @wlop of a girl` a gap remains.
- Unknown artists stay in the prompt as plain text; the console shows a warning.
- With the Moss-Image UI preset or a Moss checkpoint selected, typing `@` opens a list of matching artists.
- Artists in the negative prompt are ignored.

**Several artists**

- `concat` (default): every artist is added separately.
- `blend`: the artists are averaged into one style.

**Strength**

- `(@wlop:0.7), a girl on a beach` turns an artist down, `(@wlop:1.3)` up. `1` is the trained strength, `0` is off.
- The **Artist strength** slider does the same for all artists at once and is multiplied with their weights.
- In `blend` mode with several artists, `(@wlop:1.5), (@yuumei:0.5)` sets their shares of the mix instead.

The formula is the same as in the ComfyUI node (`linear`). Forge Neo has no such setting for Moss-Image, so the
extension adds it while the webui runs. An update of Forge Neo's Moss-Image code could break this part.

## License

The code is MIT licensed and partly based on the MIT licensed ComfyUI nodes from the embeddings repository.

The artist table is **not** part of this extension. It is licensed CC BY-NC 4.0, for non-commercial use only. Artists
can opt out; updating the table also updates the opt-out list, and artists on it can no longer be used.
