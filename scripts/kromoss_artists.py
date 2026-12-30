import logging
from pathlib import Path

import gradio as gr
from fastapi import FastAPI

from backend.logging import setup_logger
from kromoss_artists_lib import hook, table
from modules import errors, script_callbacks, scripts, shared
from modules.paths_internal import models_path
from modules.ui_components import InputAccordion

setup_logger(logging.getLogger("kromoss_artists"))

DEFAULT_FOLDER = Path(models_path) / "artist_embeddings"
SECTION = ("kromoss_artists", "Kromoss Artists")
AUTOMATIC = "Automatic"


def table_folder() -> Path:
    custom = str(shared.opts.data.get("kromoss_artists_folder") or "").strip().strip('"')
    return Path(custom) if custom else DEFAULT_FOLDER


def table_path() -> Path | None:
    """Table chosen in the settings; falls back to the standard one, then to whatever is there."""
    folder = table_folder()
    files = table.list_tables(folder)
    for candidate in (shared.opts.data.get("kromoss_artists_table"), table.TABLE_FILE, *files):
        if candidate in files:
            return folder / candidate
    return None


class KromossArtists(scripts.Script):
    def title(self):
        return "Kromoss Artists"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        with InputAccordion(False, label=self.title(), elem_id=self.elem_id("enable")) as enabled:
            mode = gr.Radio(["concat", "blend"], value="concat", label="Artist embeddings blend type", elem_id=self.elem_id("mode"))
            strength = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="Global Artist embeddings strength", elem_id=self.elem_id("strength"))

        self.infotext_fields = [
            # switch on for images made with an artist, otherwise leave it as it is
            (enabled, lambda params: True if "Kromoss artist mode" in params else None),
            (mode, "Kromoss artist mode"),
            (strength, "Kromoss artist strength"),
        ]
        return [enabled, mode, strength]

    def process(self, p, enabled=False, mode="concat", strength=1.0, *args):
        hook.STATE.enabled = bool(enabled)
        hook.STATE.mode = "blend" if mode == "blend" else "concat"
        hook.STATE.path = table_path()
        hook.STATE.strength = max(0.0, float(strength))

        if enabled and hook.STATE.path and getattr(p.sd_model, "text_processing_engine_qwen", None).__class__.__name__ == "Qwen359BEngine":
            if any("@" in text for text in p.all_prompts):
                p.extra_generation_params["Kromoss artist mode"] = hook.STATE.mode
                p.extra_generation_params["Kromoss artist strength"] = hook.STATE.strength


def table_args() -> dict:
    choices = [AUTOMATIC, *table.list_tables(table_folder())]
    # a selected file that is gone has to stay in the list, otherwise no setting at all could be applied
    current = shared.opts.data.get("kromoss_artists_table", AUTOMATIC)
    if current not in choices:
        choices.append(current)
    return {"choices": choices}


def download_ui(value="", elem_id=None, **kwargs):
    """Settings entry with a button; the status text stands in for the option's value."""
    with gr.Row():
        button = gr.Button("Download / update table", elem_id="kromoss_artists_download")
        status = gr.HTML(value, elem_id=elem_id)

    # missing if the user has moved the option to the quicksettings
    dropdown = shared.settings_components.get("kromoss_artists_table")

    def download(progress=gr.Progress()):
        try:
            message = table.download(table_folder(), lambda f: progress(f, desc="Downloading artist table"))
        except Exception as e:
            errors.report("[Kromoss Artists] download failed", exc_info=True)
            message = f"Download failed: {e}"
        return [message, gr.update(**table_args())] if dropdown else message

    button.click(download, outputs=[status, dropdown] if dropdown else [status])
    return status


def on_ui_settings():
    def add(key: str, info: shared.OptionInfo):
        info.section = SECTION
        info.category_id = "ui"
        shared.opts.add_option(key, info)

    add(
        "kromoss_artists_folder",
        shared.OptionInfo("", "Artist table folder", gr.Textbox, {"max_lines": 1, "placeholder": str(DEFAULT_FOLDER)}).info("leave empty for models/artist_embeddings; apply the settings before you refresh the list or download"),
    )
    add(
        "kromoss_artists_table",
        shared.OptionInfo(AUTOMATIC, "Artist table", gr.Dropdown, table_args, refresh=lambda: None).info("Automatic uses the downloaded one"),
    )
    download = shared.OptionInfo("About 230 MB from Hugging Face, for non-commercial use only.", "", download_ui)
    download.do_not_save = True
    add("kromoss_artists_download", download)


def on_app_started(_demo, app: FastAPI):
    def search(q: str = "", limit: int = 20):
        path = table_path()
        if path is None:
            return {"artists": []}
        try:
            return {"artists": table.load(path).search(q, max(1, min(limit, 100)))}
        except Exception as e:
            return {"artists": [], "error": str(e)}

    app.add_api_route("/kromoss-artists/search", search, methods=["GET"])


if hook.install():
    script_callbacks.on_ui_settings(on_ui_settings)
    script_callbacks.on_app_started(on_app_started)
