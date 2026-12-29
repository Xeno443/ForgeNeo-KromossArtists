// "@artist" suggestions in the positive prompt boxes, only while the panel is on and a Moss preset or checkpoint is selected.
(function () {
    const PROMPTS = "#txt2img_prompt textarea, #img2img_prompt textarea, #hires_prompt textarea";

    let popup = null;
    let box = null;
    let items = [];
    let active = 0;
    let timer = null;
    let request = 0;

    function mossActive() {
        const fields = gradioApp().querySelectorAll("#forge_ui_preset input, #setting_sd_model_checkpoint input");
        return [...fields].some((field) => /moss/i.test(field.value));
    }

    function panelOn(textarea) {
        const tab = textarea.closest("#img2img_prompt") ? "img2img" : "txt2img";
        const checkbox = document.getElementById(`script_${tab}_kromoss_artists_enable-visible-checkbox`);
        return checkbox !== null && checkbox.checked;
    }

    // The "@..." being typed: from the last "@" in this comma-separated part up to the caret.
    function currentTag(textarea) {
        const caret = textarea.selectionStart;
        if (caret !== textarea.selectionEnd) return null;
        const part = textarea.value.slice(0, caret).split(/[,\n]/).pop();
        const match = part.match(/(?:^|[^\w@])@([^@]*)$/);
        if (!match || /:[\d.]*\)?$/.test(match[1])) return null;
        return { start: caret - match[1].length - 1, end: caret, query: match[1] };
    }

    function hide() {
        request++;
        clearTimeout(timer);
        items = [];
        if (popup) popup.style.display = "none";
        document.body.classList.remove("kromoss-artists-open");
    }

    function highlight() {
        [...popup.children].forEach((row, i) => {
            row.classList.toggle("active", i === active);
            if (i === active) row.scrollIntoView({ block: "nearest" });
        });
    }

    function accept(index) {
        const tag = currentTag(box);
        if (!tag || !items[index]) return hide();
        const text = box.value;
        const after = text.slice(tag.end);
        const insert = "@" + items[index].name + (/^\s*[,):\]|]/.test(after) ? "" : ", ");
        box.value = text.slice(0, tag.start) + insert + after.replace(/^ +/, "");
        box.selectionStart = box.selectionEnd = tag.start + insert.length;
        hide();
        updateInput(box);
        hide();
        box.focus();
    }

    function show() {
        if (!popup) {
            popup = document.createElement("div");
            popup.id = "kromoss_artists_popup";
            document.body.appendChild(popup);
        }
        popup.replaceChildren(
            ...items.map((item, i) => {
                const row = document.createElement("div");
                const name = document.createElement("span");
                const count = document.createElement("span");
                name.textContent = "@" + item.name;
                count.textContent = item.count || "";
                row.append(name, count);
                row.addEventListener("mousedown", (e) => {
                    e.preventDefault();
                    accept(i);
                });
                return row;
            }),
        );
        const rect = box.getBoundingClientRect();
        popup.style.left = `${rect.left}px`;
        popup.style.top = `${rect.bottom + 4}px`;
        popup.style.display = "block";
        document.body.classList.add("kromoss-artists-open");
        active = 0;
        highlight();
    }

    function update(textarea) {
        const tag = mossActive() && panelOn(textarea) ? currentTag(textarea) : null;
        if (!tag) return hide();
        box = textarea;
        clearTimeout(timer);
        const id = ++request;
        timer = setTimeout(async () => {
            try {
                const response = await fetch(`./kromoss-artists/search?q=${encodeURIComponent(tag.query)}`);
                const data = await response.json();
                if (id !== request) return;
                items = data.artists;
                if (items.length) show();
                else hide();
            } catch {
                if (id === request) hide();
            }
        }, 80);
    }

    document.addEventListener("input", (e) => {
        if (e.target instanceof HTMLTextAreaElement && e.target.matches(PROMPTS)) update(e.target);
    });

    document.addEventListener("focusout", (e) => {
        if (e.target === box) hide();
    });

    // Capture on window, so this runs before tagcomplete's and Forge's own key handlers.
    window.addEventListener(
        "keydown",
        (e) => {
            if (!items.length || e.target !== box || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey) return;
            if (e.key === "ArrowDown") active = (active + 1) % items.length;
            else if (e.key === "ArrowUp") active = (active + items.length - 1) % items.length;
            else if (e.key === "Enter" || e.key === "Tab") accept(active);
            else if (e.key === "Escape") hide();
            else return;
            e.preventDefault();
            e.stopImmediatePropagation();
            if (items.length) highlight();
        },
        true,
    );
})();
