# local-stt

Local speech-to-text with a browser GUI. Runs [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3, float16) on your own GPU and serves a [Gradio](https://www.gradio.app/) app on `127.0.0.1`. Nothing leaves your machine: no cloud API, no share link.

> Built with Grok.

## Features
- Upload an audio or video file, or record from the microphone.
- Models: `large-v3` (default, most accurate), `large-v3-turbo`, `medium`, `small`.
- Device "Auto" uses the GPU and falls back to CPU (int8) if CUDA fails.
- Language auto-detect or pick one. VAD skips silence. Beam size 5.
- Results as plain text and timestamped segments, with `.txt` and `.srt` downloads. Files are also saved to `transcripts/`.

## Run (Windows)
```bat
py -3.11 -m venv venv
venv\Scripts\pip install -r requirements.txt
start_stt.bat
```
Your browser opens at http://127.0.0.1:7860. Close the window to stop it. Change the port with the `STT_PORT` environment variable.

cuBLAS and cuDNN come from the pip packages in `requirements.txt` and are loaded at startup. `app.py` also looks for an optional ffmpeg in `%LOCALAPPDATA%\ffmpeg\bin`; any ffmpeg on `PATH` works too.

## Notes
- The first use of each model downloads it to the Hugging Face cache (large-v3 is about 3 GB).
- Self-test: `venv\Scripts\python.exe app.py --test some.wav`
- Developed on an RTX 3060 (12 GB) with Python 3.11.

## License
MIT
