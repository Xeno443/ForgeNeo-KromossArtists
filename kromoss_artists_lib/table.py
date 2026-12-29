"""Artist embedding table: vocabulary lookup, row loading, prefix building and download.

File format, vocab checks and blend math follow the MIT licensed ComfyUI nodes from
https://huggingface.co/lodestones/kromoss-artist-embeddings
"""

import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import torch
from safetensors import safe_open

log = logging.getLogger("kromoss_artists")

REPO = "lodestones/kromoss-artist-embeddings"
TABLE_FILE = "artist_embeddings_nolora.safetensors"
OPT_OUT_FILE = "opt_out.json"
EMBED_DIM = 4096


def normalize(name: str) -> str:
    """Comparison key: case, underscores, repeated spaces and escaped parentheses don't matter."""
    name = name.replace("\\(", "(").replace("\\)", ")").replace("_", " ")
    return " ".join(name.lower().split())


class ArtistTable:
    def __init__(self, path: Path):
        self.path = Path(path)
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "weight" not in f.keys() or "vocab_json" not in meta:
                raise ValueError(f"{self.path.name} is not an artist embedding table")
            rows, dim = f.get_slice("weight").get_shape()

        vocab = json.loads(meta["vocab_json"])
        self.artists: list[str] = [str(a) for a in vocab["artists"]]

        payload = json.dumps({"version": int(vocab.get("version", 1)), "artists": self.artists}, ensure_ascii=False, separators=(",", ":"))
        sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        for expected in (vocab.get("sha256"), meta.get("vocab_sha256")):
            if expected and expected != sha:
                raise ValueError(f"{self.path.name}: artist list does not match its checksum")

        counts = vocab.get("counts") or {}
        if isinstance(counts, list):
            counts = dict(zip(self.artists, counts))
        self.counts = {a: int(counts.get(a, 0)) for a in self.artists}

        tokens = vocab.get("token_counts")
        if tokens is None:
            tokens = [1] * len(self.artists)
        elif isinstance(tokens, dict):
            tokens = [int(tokens.get(a, 1)) for a in self.artists]
        if len(self.artists) == 1 and vocab.get("token_counts") is None:
            tokens = [rows]
        if dim != EMBED_DIM or len(tokens) != len(self.artists) or min(tokens, default=0) < 1 or sum(tokens) != rows:
            raise ValueError(f"{self.path.name}: {rows}x{dim} vectors do not match its list of {len(self.artists)} artists")

        self.spans: list[tuple[int, int]] = []
        start = 0
        for n in tokens:
            self.spans.append((start, start + n))
            start += n

        blocked = self._read_opt_outs()
        self.by_key: dict[str, int] = {}
        for i, name in enumerate(self.artists):
            if (key := normalize(name)) not in blocked:
                self.by_key.setdefault(key, i)
        self.max_key = max(map(len, self.by_key), default=0)

        ranked = sorted(self.by_key.items(), key=lambda kv: (-self.counts[self.artists[kv[1]]], kv[0]))
        self.ranked: list[tuple[str, str]] = [(key, self.artists[i]) for key, i in ranked]
        self._rows: dict[int, torch.Tensor] = {}

    def _read_opt_outs(self) -> set[str]:
        """An older table can still hold artists that have opted out since."""
        file = self.path.parent / OPT_OUT_FILE
        if not file.is_file():
            return set()
        try:
            entries = json.loads(file.read_text(encoding="utf-8")).get("artists", [])
            return {normalize(str(e["artist"] if isinstance(e, dict) else e)) for e in entries}
        except Exception as e:
            log.warning(f"Could not read {file.name}: {e}")
            return set()

    def find(self, name: str) -> int | None:
        return self.by_key.get(normalize(name))

    def search(self, query: str, limit: int = 20) -> list[dict]:
        q = normalize(query.lstrip("@"))
        groups = ([], [], [])
        for key, name in self.ranked:
            if key == q:
                groups[0].append(name)
            elif key.startswith(q):
                groups[1].append(name)
            elif q in key:
                groups[2].append(name)
        return [{"name": n, "count": self.counts[n]} for n in (groups[0] + groups[1] + groups[2])[:limit]]

    def vectors(self, index: int) -> torch.Tensor:
        """Read only this artist's rows from disk; the file is not kept open."""
        if index not in self._rows:
            start, end = self.spans[index]
            with safe_open(str(self.path), framework="pt", device="cpu") as f:
                self._rows[index] = f.get_slice("weight")[start:end].float().clone()
        return self._rows[index]

    def prefix(self, artists: list[tuple[int, float]], mode: str) -> torch.Tensor:
        """``[K, 4096]`` tokens to put in front of the encoded prompt."""
        rows = [self.vectors(i) for i, _ in artists]
        if mode != "blend" or len(rows) == 1:
            return torch.cat(rows, dim=0)

        if len({r.shape[0] for r in rows}) > 1:
            pooled = []
            for r in rows:
                mean = r.mean(dim=0, keepdim=True)
                pooled.append(mean * (r.norm(dim=-1).mean() / mean.norm(dim=-1, keepdim=True).clamp_min(1e-6)))
            rows = pooled

        stacked = torch.stack(rows)
        w = torch.tensor([weight for _, weight in artists], dtype=torch.float32).view(-1, 1, 1)
        w = w / w.sum().clamp_min(1e-8)
        mixed = (stacked * w).sum(dim=0)
        # averaging shortens the vector, so restore the average length
        norm = (stacked.norm(dim=-1, keepdim=True) * w).sum(dim=0)
        return mixed * (norm / mixed.norm(dim=-1, keepdim=True).clamp_min(1e-6))


_lock = threading.Lock()
_loaded: dict[str, tuple[tuple, ArtistTable]] = {}


def signature(path: Path) -> tuple:
    """Changes whenever the table or the opt-out list next to it changes."""
    out = [str(path)]
    for file in (path, path.parent / OPT_OUT_FILE):
        try:
            st = file.stat()
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def load(path: Path) -> ArtistTable:
    sig = signature(path)
    with _lock:
        cached = _loaded.get(str(path))
        if cached is None or cached[0] != sig:
            cached = (sig, ArtistTable(path))
            _loaded[str(path)] = cached
        return cached[1]


def list_tables(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.glob("*.safetensors")) if folder.is_dir() else []


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(folder: Path, progress=lambda fraction: None) -> str:
    """Fetch the current table and opt-out list. An existing table is only replaced by a verified download."""
    import requests

    folder.mkdir(parents=True, exist_ok=True)
    api = f"https://huggingface.co/api/models/{REPO}"

    def get(url, **kwargs):
        response = requests.get(url, timeout=30, **kwargs)
        response.raise_for_status()
        return response

    # the repo changes hourly, so pin everything to one revision
    revision = get(api).json()["sha"]
    files = {e["path"]: e for e in get(f"{api}/tree/{revision}").json()}
    base = f"https://huggingface.co/{REPO}/resolve/{revision}"

    opt_out = get(f"{base}/{OPT_OUT_FILE}").content
    json.loads(opt_out)
    (folder / OPT_OUT_FILE).write_bytes(opt_out)

    expected = files[TABLE_FILE]["lfs"]["oid"]
    size = int(files[TABLE_FILE]["size"])
    target = folder / TABLE_FILE
    if target.is_file() and target.stat().st_size == size and _sha256(target) == expected:
        return f"Already up to date ({len(load(target).artists):,} artists)."

    part = target.with_suffix(".part")
    try:
        done = 0
        with get(f"{base}/{TABLE_FILE}", stream=True) as response, open(part, "wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
                progress(done / size)
        if _sha256(part) != expected:
            raise ValueError("the downloaded file is damaged (checksum mismatch), please try again")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    return f"Downloaded {len(load(target).artists):,} artists."
