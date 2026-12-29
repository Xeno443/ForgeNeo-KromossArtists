import logging
from pathlib import Path

import gradio as gr
from fastapi import FastAPI

from backend.logging import setup_logger
from kromoss_artists_lib import hook, table
from modules import errors, script_callbacks, scripts
from modules.paths_internal import models_path
from modules.ui_components import InputAccordion

setup_logger(logging.getLogger("kromoss_artists"))

FOLDER = Path(models_path) / "artist_embeddings"


def table_choices() -> list[str]:
    return table.list_tables(FOLDER)


def resolve(name: str | None) -> Path | None:
    """Selected table; falls back to the standard one, then to whatever is there."""
    choices = table_choices()
    for candidate in (name, table.TABLE_FILE, *choices):
        if candidate in choices:
            return FOLDER / candidate
    return None


class KromossArtists(scripts.Script):
    def title(self):
        return "Kromoss Artists"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with InputAccordion(True, label=self.title(), elem_id=self.elem_id("enable")) as enabled:
            gr.Markdown("Type `@artist` in the prompt, e.g. `@wlop, @yuumei, a girl on a beach`. Only affects Moss-Image; made for Kromoss checkpoints.")
            mode = gr.Radio(["concat", "blend"], value="concat", label="Several artists", info="concat: every artist separately; blend: average them into one style", elem_id=self.elem_id("mode"))
            strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Artist strength", info="for all artists; use (@name:0.7) in the prompt for a single one (in blend mode with several artists: its share)", elem_id=self.elem_id("strength"))
            with gr.Row():
                choices = table_choices()
                current = resolve(None)
                file = gr.Dropdown(choices, value=current.name if current else None, label="Artist table", elem_id=self.elem_id("table"))
                button = gr.Button("Download / update table", elem_id=self.elem_id("download"))
            status = gr.Markdown("" if choices else "No artist table installed yet (about 230 MB, licensed for non-commercial use only).")

        file.do_not_save_to_config = True

        def on_download(progress=gr.Progress()):
            try:
                message = table.download(FOLDER, lambda f: progress(f, desc="Downloading artist table"))
            except Exception as e:
                errors.report("[Kromoss Artists] download failed", exc_info=True)
                return gr.skip(), f"Download failed: {e}"
            return gr.update(choices=table_choices(), value=table.TABLE_FILE), message

        button.click(on_download, outputs=[file, status])

        self.infotext_fields = [(mode, "Kromoss artist mode"), (strength, "Kromoss artist strength")]
        return [enabled, mode, file, strength]

    def process(self, p, enabled=True, mode="concat", file=None, strength=1.0, *args):
        hook.STATE.enabled = bool(enabled)
        hook.STATE.mode = "blend" if mode == "blend" else "concat"
        hook.STATE.path = resolve(file)
        hook.STATE.strength = max(0.0, float(strength))

        if enabled and hook.STATE.path and getattr(p.sd_model, "text_processing_engine_qwen", None).__class__.__name__ == "Qwen359BEngine":
            if any("@" in text for text in p.all_prompts):
                p.extra_generation_params["Kromoss artist mode"] = hook.STATE.mode
                p.extra_generation_params["Kromoss artist strength"] = hook.STATE.strength


def on_app_started(_demo, app: FastAPI):
    def search(q: str = "", limit: int = 20):
        path = hook.STATE.path if hook.STATE.path and hook.STATE.path.is_file() else resolve(None)
        if path is None:
            return {"artists": []}
        try:
            return {"artists": table.load(path).search(q, max(1, min(limit, 100)))}
        except Exception as e:
            return {"artists": [], "error": str(e)}

    app.add_api_route("/kromoss-artists/search", search, methods=["GET"])


if hook.install():
    script_callbacks.on_app_started(on_app_started)
