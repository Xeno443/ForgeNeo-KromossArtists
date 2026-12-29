"""Checks without a GPU or a running webui. Run with the webui's python:
python dev/test_extension.py [path to a real artist table]
"""

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kromoss_artists_lib import prompt, strength, table  # noqa: E402

NAMES = ["wlop", "yuumei", "ruu (tksymkw)", "tom fischbach", "tail-blazer", "john", "cashier:3", "@est@", "abc", "hdyly", "snake_name"]


def make_table(folder: Path) -> table.ArtistTable:
    vocab = {"version": 1, "artists": NAMES, "counts": {n: 100 - i for i, n in enumerate(NAMES)}}
    generator = torch.Generator().manual_seed(0)
    path = folder / "t.safetensors"
    save_file({"weight": torch.randn(len(NAMES), 4096, generator=generator)}, str(path), metadata={"vocab_json": json.dumps(vocab)})
    (folder / table.OPT_OUT_FILE).write_text(json.dumps({"artists": [{"artist": "HDYLY"}]}), encoding="utf-8")
    return table.load(path)


def test_prompts(t):
    # prompt -> remaining text, artists with weights, number of unknown tags
    cases = [
        ("a girl", "a girl", [], 0),
        ("@wlop, a girl", "a girl", [("wlop", 1)], 0),
        ("a girl, @wlop", "a girl", [("wlop", 1)], 0),
        ("a girl, @wlop, beach", "a girl, beach", [("wlop", 1)], 0),
        ("@wlop, @yuumei, a girl", "a girl", [("wlop", 1), ("yuumei", 1)], 0),
        ("@wlop", "", [("wlop", 1)], 0),
        ("@WLOP , a girl", "a girl", [("wlop", 1)], 0),
        ("@tom_fischbach, a girl", "a girl", [("tom fischbach", 1)], 0),
        ("@snake name, x", "x", [("snake_name", 1)], 0),
        ("@ruu (tksymkw), a girl", "a girl", [("ruu (tksymkw)", 1)], 0),
        (r"@ruu \(tksymkw\), a girl", "a girl", [("ruu (tksymkw)", 1)], 0),
        ("(@ruu (tksymkw):1.3), a girl", "a girl", [("ruu (tksymkw)", 1.3)], 0),
        ("(@wlop:1.5), (@yuumei:.5), x", "x", [("wlop", 1.5), ("yuumei", 0.5)], 0),
        ("(@wlop), x", "x", [("wlop", 1)], 0),
        ("(@wlop:0), x", "x", [], 0),
        ("@cashier:3, x", "x", [("cashier:3", 1)], 0),
        ("@est@, x", "x", [("@est@", 1)], 0),
        ("@@est@, x", "x", [("@est@", 1)], 0),
        ("a picture by @wlop of a girl", "a picture by of a girl", [("wlop", 1)], 0),
        ("@wlop.", ".", [("wlop", 1)], 0),
        ("@wlop, @wlop, x", "x", [("wlop", 1)], 0),
        # a longer or qualified name is a different artist
        ("@tail, x", "@tail, x", [], 1),
        ("@john-smith, x", "@john-smith, x", [], 1),
        ("@abc (xyz), x", "@abc (xyz), x", [], 1),
        ("@nobody, x", "@nobody, x", [], 1),
        # opted out
        ("@hdyly, x", "@hdyly, x", [], 1),
        # not a tag
        ("mail me@wlop.com", "mail me@wlop.com", [], 0),
        ("a @ b", "a @ b", [], 0),
        ("line one, @wlop\nline two", "line one\nline two", [("wlop", 1)], 0),
    ]
    for text, want, artists, unknown in cases:
        p = prompt.parse(text, t)
        got = [(NAMES[i], w) for i, w in p.artists]
        assert (p.text, got, len(p.unknown)) == (want, artists, unknown), f"{text!r} -> {p.text!r}, {got}, {p.unknown}"
    print(f"prompt parsing: {len(cases)} cases OK")


def test_vectors(t):
    a, b = t.vectors(0), t.vectors(1)
    assert torch.equal(t.prefix([(0, 1.0), (1, 1.0)], "concat"), torch.cat((a, b)))
    assert torch.equal(t.prefix([(0, 1.0)], "blend"), a)
    mixed = t.prefix([(0, 1.0), (1, 1.0)], "blend")
    assert mixed.shape == (1, 4096)
    assert torch.allclose(mixed.norm(), (a.norm() + b.norm()) / 2)
    near_a = t.prefix([(0, 9.0), (1, 1.0)], "blend")
    assert torch.cosine_similarity(near_a, a) > 0.95
    print("vectors: OK")


def test_strength(t):
    a, b, text = t.vectors(0), t.vectors(1), torch.randn(3, 4096)
    assert strength.tag(a, [0.0]) is a
    down, up = strength.weight_to_bias(0.7), strength.weight_to_bias(1.5)
    assert abs(down + 0.6) < 1e-6 and up == 1.0
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        # same length: weighted artists, same artist with another weight, no artist at all
        rows = [
            torch.cat((strength.tag(torch.cat((a, b)), [down, 0.0]), text)),
            torch.cat((strength.tag(torch.cat((b, a)), [down, up]), text)),
            torch.cat((text, text[:2])),
        ]
        context, bias = strength.untag(torch.stack(rows).to(dtype))
        want = torch.stack([torch.cat((a, b, text)), torch.cat((b, a, text)), torch.cat((text, text[:2]))]).to(dtype)
        assert torch.equal(context, want)
        assert torch.allclose(bias, torch.tensor([[down, 0, 0, 0, 0], [down, up, 0, 0, 0], [0, 0, 0, 0, 0]]))
    plain = text[None]
    assert strength.untag(plain) == (plain, None)
    print("strength tags: OK")


def test_real(path: Path):
    t = table.load(path)
    failed = []
    for i, name in enumerate(t.artists):
        if t.find(name) is None:
            continue
        for text in (f"@{name}, a girl", f"(@{name}:1.2), a girl"):
            p = prompt.parse(text, t)
            if p.text != "a girl" or [normalized(t, j) for j, _ in p.artists] != [normalized(t, i)]:
                failed.append((text, p.text, [t.artists[j] for j, _ in p.artists]))
    print(f"real table: {len(t.artists)} artists, {len(t.artists) - len(t.by_key)} hidden (duplicate spelling or opt-out), {len(failed)} parse failures")
    for f in failed[:20]:
        print("  ", f)
    norms = torch.cat([t.vectors(i) for i in range(5)]).norm(dim=-1)
    print("   vector lengths:", [round(n, 1) for n in norms.tolist()])
    print("   search 'wlo':", t.search("wlo", 3))
    assert not failed


def normalized(t, i):
    return table.normalize(t.artists[i])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        fake = make_table(Path(tmp))
        test_prompts(fake)
        test_vectors(fake)
        test_strength(fake)
    if len(sys.argv) > 1:
        test_real(Path(sys.argv[1]))
