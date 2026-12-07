"""Local speech-to-text with a browser GUI (faster-whisper + Gradio).
Runs 100% locally. Default model: Whisper large-v3 on the GPU (float16).
"""
import os
import sys
import time
import glob
import threading
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "transcripts")
os.makedirs(OUT_DIR, exist_ok=True)


def _setup_cuda_dlls():
    """Make the pip-installed cuBLAS / cuDNN DLLs visible to ctranslate2."""
    try:
        import site
        roots = list(site.getsitepackages())
    except Exception:
        roots = []
    roots.append(os.path.join(sys.prefix, "Lib", "site-packages"))
    for root in roots:
        for d in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except Exception:
                    pass
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


_setup_cuda_dlls()
FFMPEG_DIR = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Links")  # winget ffmpeg shim
if os.path.isdir(FFMPEG_DIR):
    os.environ["PATH"] = os.environ["PATH"] + os.pathsep + FFMPEG_DIR

from faster_whisper import WhisperModel  # noqa: E402

MODELS = {
    "large-v3 (most accurate, default)": "large-v3",
    "large-v3-turbo (about 2x faster, slightly less accurate)": "large-v3-turbo",
    "medium (lighter)": "medium",
    "small (fastest, least accurate)": "small",
}
DEFAULT_MODEL = "large-v3 (most accurate, default)"
DEVICES = ["Auto (GPU, fall back to CPU)", "GPU only (CUDA float16)", "CPU only (int8, slow)"]
LANGUAGES = ["Auto-detect", "en", "es", "fr", "de", "it", "pt", "nl", "ru", "uk", "pl", "tr",
             "ar", "he", "hi", "ja", "ko", "zh", "vi", "th", "id", "sv", "da", "fi", "no", "cs", "el"]

_cache = {}
_lock = threading.Lock()


def get_model(size, device_choice):
    """Return (model, device_label). Model is cached across requests."""
    want_gpu = not device_choice.startswith("CPU")
    attempts = []
    if want_gpu:
        attempts.append(("cuda", "float16"))
    if not device_choice.startswith("GPU only"):
        attempts.append(("cpu", "int8"))
    last_err = None
    for device, ctype in attempts:
        key = (size, device, ctype)
        if key in _cache:
            return _cache[key], f"{device} {ctype}"
        try:
            m = WhisperModel(size, device=device, compute_type=ctype)
            _cache[key] = m
            return m, f"{device} {ctype}"
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"Could not load model {size}: {last_err}")


def _ts(t, srt=False):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    sep = "," if srt else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _run(model, path, language, vad, beam):
    segments, info = model.transcribe(
        path,
        language=None if language == "Auto-detect" else language,
        beam_size=int(beam),
        vad_filter=bool(vad),
    )
    return list(segments), info  # iterate here so GPU errors surface now


def transcribe_path(path, model_label=DEFAULT_MODEL, device_choice=DEVICES[0],
                    language="Auto-detect", vad=True, beam=5):
    """Core pipeline shared by the GUI and the self-test. Returns a dict."""
    size = MODELS.get(model_label, model_label)
    t0 = time.time()
    with _lock:
        model, dev = get_model(size, device_choice)
        try:
            segs, info = _run(model, path, language, vad, beam)
        except Exception as e:  # noqa: BLE001
            if dev.startswith("cuda") and not device_choice.startswith("GPU only"):
                # CUDA failed at runtime (e.g. missing DLL): retry on CPU
                _cache.pop((size, "cuda", "float16"), None)
                model, dev = get_model(size, "CPU only (int8, slow)")
                segs, info = _run(model, path, language, vad, beam)
                dev += f" (CUDA failed: {e})"
            else:
                raise
    elapsed = time.time() - t0
    text = " ".join(s.text.strip() for s in segs).strip()
    timestamped = "\n".join(f"[{_ts(s.start)} --> {_ts(s.end)}] {s.text.strip()}" for s in segs)
    srt = "\n".join(
        f"{i}\n{_ts(s.start, True)} --> {_ts(s.end, True)}\n{s.text.strip()}\n"
        for i, s in enumerate(segs, 1)
    )
    stem = os.path.splitext(os.path.basename(path))[0][:60]
    stem = "".join(c for c in stem if c.isalnum() or c in " -_") or "transcript"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    txt_path = os.path.join(OUT_DIR, f"{stem}_{stamp}.txt")
    srt_path = os.path.join(OUT_DIR, f"{stem}_{stamp}.srt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt)
    status = (f"Model: {size} | Device: {dev} | Language: {info.language} "
              f"(p={info.language_probability:.2f}) | Audio: {info.duration:.1f}s | "
              f"Time: {elapsed:.1f}s | Saved to {OUT_DIR}")
    return {"text": text, "timestamped": timestamped, "txt": txt_path, "srt": srt_path,
            "status": status, "elapsed": elapsed, "device": dev}


def gui_transcribe(upload, mic, model_label, device_choice, language, vad, beam):
    path = upload or mic
    if not path:
        return "Upload a file or record from the microphone first.", "", None, None, ""
    path = getattr(path, "name", path)
    try:
        r = transcribe_path(path, model_label, device_choice, language, vad, beam)
    except Exception as e:  # noqa: BLE001
        return f"Error: {e}", "", None, None, "Failed"
    return r["text"], r["timestamped"], r["txt"], r["srt"], r["status"]


def build_ui():
    import gradio as gr
    with gr.Blocks(title="Local Speech-to-Text") as demo:
        gr.Markdown("# Local Speech-to-Text\nRuns entirely on this PC (Whisper via faster-whisper). "
                    "Nothing is uploaded anywhere. The first run downloads the model.")
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="Upload audio or video file",
                                 file_types=["audio", "video"], type="filepath")
                mic = gr.Audio(label="...or record from microphone", sources=["microphone"],
                               type="filepath")
                model = gr.Dropdown(list(MODELS), value=DEFAULT_MODEL, label="Model")
                device = gr.Dropdown(DEVICES, value=DEVICES[0], label="Device")
                language = gr.Dropdown(LANGUAGES, value="Auto-detect", label="Language")
                vad = gr.Checkbox(value=True, label="Skip silence (VAD filter)")
                beam = gr.Slider(1, 10, value=5, step=1, label="Beam size")
                btn = gr.Button("Transcribe", variant="primary")
            with gr.Column():
                status = gr.Textbox(label="Status", interactive=False)
                text = gr.Textbox(label="Transcript", lines=10, buttons=["copy"])
                ts = gr.Textbox(label="Timestamped segments", lines=10, buttons=["copy"])
                with gr.Row():
                    txt_file = gr.File(label="Download .txt")
                    srt_file = gr.File(label="Download .srt")
        btn.click(gui_transcribe, [upload, mic, model, device, language, vad, beam],
                  [text, ts, txt_file, srt_file, status])
    return demo


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--test":
        r = transcribe_path(sys.argv[2])
        print(r["status"])
        print("TRANSCRIPT:", r["text"])
        sys.exit(0)
    port = int(os.environ.get("STT_PORT", "7860"))
    build_ui().queue().launch(server_name="127.0.0.1", server_port=port, inbrowser=True,
                              share=False)