# cohere-transcribe-ui

A local web UI for Cohere Transcribe 2. The Python server uses [Earshot’s 4-bit Nano export](https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4) with native ONNX Runtime on the CPU. The same model powers files, recordings, and live transcription.

Here's [background on this project](https://simonwillison.net/2026/Dec/7/transcribe-2/) and [a video demo on YouTube](https://www.youtube.com/watch?v=Zru_YHvgCFM).

## Requirements

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- `ffmpeg` on your `PATH`

## Install

```bash
make install
```

This installs native ONNX Runtime and yt-dlp. YouTube downloads also need a JavaScript runtime such as [Deno](https://deno.com/).

Run `make install-server-models` to install Transformers and PyTorch for the original Nano and Full models. Those models can use an Apple Silicon or NVIDIA GPU when available.

## Run

```bash
.venv/bin/python server.py
```

Then open http://127.0.0.1:8777/

The server downloads about 308 MB of quantized weights on first startup and caches them for later runs. Select **Nano (450M)** to use the original model when its optional dependencies are installed.

Options:

- `--full` - also preload the original Nano and Full models (0.9 GB and 4.3 GB of weights) and enable *Compare models*.
- `--host` - address to listen on (default `127.0.0.1`)
- `--port` - port to listen on (default `8777`)

## Using it

- **Transcribe a file**: drop an audio or video file on the page (or use *Choose file*), pick a language and mode (and optionally a model), then click *Transcribe*.
- **Record**: *Record from microphone* records a clip, then transcribes it when you stop.
- **Live transcription**: transcribes as you speak. Text updates about every 0.3s, corrections flash, and text turns solid once committed after a pause.
- **Compare models** (with `--full`): runs Nano and Full on the same audio and highlights where the transcripts differ.
- With *Word timestamps* on, click any word (or table row) to play from that point. Download the result as SRT or JSON.
- **Playback**: Space plays and pauses, ← and → skip 5 seconds. When you scroll down past the player, it floats in the bottom right corner.

Language can be set or auto-detected; pick it explicitly for clips under about 4 seconds. *Verbatim* keeps fillers like "uh"; *Clean* removes them.

## Using it from other devices

Browsers only allow microphone access over HTTPS (or on localhost). With [Tailscale](https://tailscale.com/), you can serve it over HTTPS to your tailnet:

```bash
tailscale serve --bg --https=8777 http://127.0.0.1:8777
```

Then open `https://<your-machine>.<your-tailnet>.ts.net:8777/`. Stop serving with `tailscale serve --https=8777 off`.

## License

Apache 2.0, see [LICENSE](LICENSE). The Cohere Transcribe 2 models and [Earshot assets](earshot_assets/README.md) are also released under Apache 2.0.

## Screenshot

![Screenshot of the Cohere Transcribe 2 web page after a live transcription. A dashed drop zone reads "Drop an audio or video file here" with Choose file, Record from microphone and Live transcription buttons. Below are dropdowns set to Model: Nano (450M), Language: Auto-detect and Mode: Verbatim (keep fillers), a checked Word timestamps box, and Transcribe and Compare models buttons. An audio player holds the 6-second recording, a status line reads "Live: 6.6s of audio, 1 committed segment(s)", and the transcript says "This is a quick demo of live transcription." Copy text, Download SRT and Download JSON buttons sit above a collapsed Details section and a Word timestamps table, which starts with a 1.28 second pause followed by "This" from 1.28 to 1.73 seconds, "is" from 1.81 to 1.95 and "a" from 1.95 to 2.07.](cohere-transcribe-ui.webp)
