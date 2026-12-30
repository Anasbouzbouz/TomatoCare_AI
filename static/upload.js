const form = document.querySelector("#upload-form");
const gallery = document.querySelector("#gallery");
const camera = document.querySelector("#camera");
const dropZone = document.querySelector("#drop-zone");
const preview = document.querySelector("#preview");
const status = document.querySelector("#upload-status");
const submit = document.querySelector("#submit-image");
let previewUrl;

function clearPreview() {
    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = undefined;
    }
    preview.hidden = true;
    preview.removeAttribute("src");
}

function showPreview(file) {
    clearPreview();
    if (!file) return;
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
}

for (const [active, other] of [[gallery, camera], [camera, gallery]]) {
    active.addEventListener("change", () => {
        if (active.files.length) other.value = "";
        showPreview(active.files[0] || other.files[0]);
        status.textContent = "";
    });
}

dropZone.addEventListener("dragover", (event) => {
    if (!Array.from(event.dataTransfer.types).includes("Files")) return;
    event.preventDefault();
    dropZone.classList.add("is-dragging");
});

dropZone.addEventListener("dragleave", (event) => {
    if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("is-dragging");
});

dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
    if (event.dataTransfer.files.length !== 1) {
        status.textContent = "Drop one image at a time.";
        return;
    }
    try {
        gallery.files = event.dataTransfer.files;
        if (gallery.files.length !== 1) throw new Error("File selection unavailable");
    } catch {
        status.textContent = "Use the gallery button to select this image.";
        return;
    }
    camera.value = "";
    showPreview(gallery.files[0]);
    status.textContent = "";
});

form.addEventListener("submit", (event) => {
    if (!gallery.files.length && !camera.files.length) {
        event.preventDefault();
        status.textContent = "Choose a JPEG or PNG image first.";
        gallery.focus();
        return;
    }
    submit.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.textContent = "Analyzing image…";
});

window.addEventListener("pagehide", clearPreview);
window.addEventListener("pageshow", (event) => {
    if (event.persisted) {
        submit.disabled = false;
        form.removeAttribute("aria-busy");
        status.textContent = "";
        showPreview(gallery.files[0] || camera.files[0]);
    }
});
document.querySelector("#result")?.focus();
