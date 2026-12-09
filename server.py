"""Local web UI for Cohere Transcribe 2, using Earshot Nano by default.

Run with:  .venv/bin/python server.py   then open http://127.0.0.1:8777/
"""

import asyncio
import collections
import contextlib
import importlib.util
import json
import re
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

import numpy as np
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from earshot_onnx import MODEL_ID as EARSHOT_ID, SAMPLE_RATE, EarshotNano, split_audio

MODELS = {
    "earshot": {"id": EARSHOT_ID, "label": "Earshot Nano (4-bit)"},
    "nano": {"id": "CohereLabs/cohere-transcribe-2.0-nano", "label": "Nano (450M)"},
    "full": {"id": "CohereLabs/cohere-transcribe-2.0", "label": "Full (2B)"},
}
DEFAULT_MODEL = "earshot"
enabled_models = [DEFAULT_MODEL]
if all(importlib.util.find_spec(package) for package in ("torch", "torchaudio", "transformers")):
    enabled_models.append("nano")
LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
HERE = pathlib.Path(__file__).parent
# Optional: the YouTube URL field only appears when yt-dlp is installed
HAS_YTDLP = importlib.util.find_spec("yt_dlp") is not None
# Only YouTube URLs are fetched, so the server can't be used to request arbitrary URLs
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}

state = {"device": "cpu", "models": {}, "status": {key: "available" for key in MODELS}}
lock = threading.Lock()  # one inference at a time
load_lock = threading.Lock()


class ModelNotReady(Exception):
    pass


def pick_device():
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def ensure_model(key):
    if state["status"][key] == "ready":
        return
    with load_lock:
        if state["status"][key] != "ready":
            load_model(key)


def load_model(key):
    model_id = MODELS[key]["id"]
    state["status"][key] = "loading"
    print(f"Loading {model_id}...")
    try:
        if key == "earshot":
            state["models"][key] = EarshotNano()
        else:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            # Loading from the snapshot keeps the alignment tokenizer available offline.
            path = snapshot_download(model_id)
            processor = AutoProcessor.from_pretrained(path)
            device = pick_device()
            dtype = torch.float32 if device == "cpu" else "auto"
            model = AutoModelForSpeechSeq2Seq.from_pretrained(path, device_map=device, dtype=dtype)
            state["models"][key] = (processor, model)
        transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "en", "verbatim", True, key)
    except Exception as e:
        state["models"].pop(key, None)
        state["status"][key] = f"error: {e}"
        print(f"Failed to load {model_id}: {e}")
        return
    state["status"][key] = "ready"
    print(f"{model_id} ready.")


def decode_audio(data: bytes) -> np.ndarray:
    """Decode any audio/video format ffmpeg understands to 16 kHz mono float32."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0",
         "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"],
        input=data, capture_output=True,
    )
    if proc.returncode != 0:
        raise ValueError(proc.stderr.decode(errors="replace").strip() or "ffmpeg failed")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def download_youtube(url: str) -> tuple[bytes, str, str]:
    """Download a YouTube video's audio track with yt-dlp. Returns (data, title, file extension)."""
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--quiet", "--no-warnings", "--no-playlist",
             "-f", "bestaudio[ext=m4a]/bestaudio/best", "-o", f"{tmp}/%(title).150B.%(ext)s", "--", url],
            stdin=subprocess.DEVNULL, capture_output=True,
        )
        if proc.returncode != 0:
            raise ValueError(proc.stderr.decode(errors="replace").strip() or "yt-dlp failed")
        path = next(pathlib.Path(tmp).iterdir())
        return path.read_bytes(), path.stem, path.suffix.lstrip(".")


def transcribe(audio: np.ndarray, language, mode: str, timestamps: bool, model_key: str = DEFAULT_MODEL,
               on_chunk=None) -> dict:
    """With `on_chunk`, calls on_chunk(done, total, text, words) once before the first chunk and after each one."""
    if model_key not in state["models"]:
        raise ModelNotReady(f"{MODELS[model_key]['label']} is not ready ({state['status'][model_key]})")
    if model_key == "earshot":
        return transcribe_earshot(state["models"][model_key], audio, language, mode, timestamps, on_chunk)
    import torch
    from transformers import BatchFeature

    processor, model = state["models"][model_key]
    with lock, torch.inference_mode():
        start = time.perf_counter()
        # The processor splits long audio into chunks of up to 35 s at quiet points. Generate them one at a time:
        # as a single batch, GPU memory grows with the length of the audio and long videos run out of it.
        inputs = processor.apply_transcription_request(audio, language=language, transcript_mode=mode)
        hop = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
        texts, words, offset = [], [], 0.0
        total = len(inputs["audio_chunk_index"])
        if on_chunk:
            on_chunk(0, total, "", [])
        for row in range(total):
            chunk = BatchFeature({k: v[row:row + 1] for k, v in inputs.items() if k != "audio_chunk_index"})
            chunk = chunk.to(model.device, dtype=model.dtype)
            chunk_words = []
            if timestamps:
                out = model.generate(**chunk, return_alignment_logits=True)
                text = processor.decode(out.sequences[0], skip_special_tokens=True)
                aligned = processor.align_word_timestamps(
                    text, out.alignment_logits, chunk["attention_mask"], language=language)
                # Word times are relative to the chunk: shift them by where it starts
                chunk_words = [
                    {"text": w["text"], "start": round(offset + w["timestamp"][0], 2),
                     "end": round(offset + w["timestamp"][1], 2)}
                    for w in aligned["chunks"]
                ]
                words += chunk_words
            else:
                text = processor.decode(model.generate(**chunk)[0], skip_special_tokens=True)
            if text:
                texts.append(text)
            offset += chunk["attention_mask"].sum().item() * hop
            if on_chunk:
                on_chunk(row + 1, total, text, chunk_words)
        elapsed = time.perf_counter() - start
    # join_words leaves out the space between Chinese and Japanese chunks, as the processor does
    text = join_words([{"text": t} for t in texts])
    return {"text": text, "words": words if timestamps else None, "elapsed": elapsed, "model": model_key}


def transcribe_earshot(model, audio, language, mode, timestamps, on_chunk):
    texts, words = [], []
    chunks = list(split_audio(audio))
    with lock:
        start = time.perf_counter()
        if on_chunk:
            on_chunk(0, len(chunks), "", [])
        for i, (start_sample, chunk) in enumerate(chunks, 1):
            text, chunk_words = model.transcribe_chunk(chunk, language, mode, timestamps)
            offset = start_sample / SAMPLE_RATE
            for word in chunk_words:
                word["start"] = round(word["start"] + offset, 2)
                word["end"] = round(word["end"] + offset, 2)
            if text:
                texts.append({"text": text})
            words.extend(chunk_words)
            if on_chunk:
                on_chunk(i, len(chunks), text, chunk_words)
        elapsed = time.perf_counter() - start
    return {"text": join_words(texts), "words": words if timestamps else None,
            "elapsed": elapsed, "model": "earshot"}


async def homepage(request: Request):
    # no-cache: browsers (Safari especially) otherwise keep showing an old copy of the page
    return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-cache"})


async def robots_txt(request: Request):
    return PlainTextResponse("User-agent: *\nDisallow: /\n")


async def info(request: Request):
    return JSONResponse({
        "device": state["device"],
        "languages": LANGUAGES,
        "youtube": HAS_YTDLP,
        "models": [{"key": k, "id": m["id"], "label": m["label"], "status": state["status"][k]}
                   for k, m in MODELS.items() if k in enabled_models],
    })


async def transcribe_endpoint(request: Request):
    form = await request.form()
    upload = form.get("audio")
    if upload is None or isinstance(upload, str):
        return JSONResponse({"error": "No audio file provided"}, status_code=400)
    language = form.get("language") or None
    if language is not None and language not in LANGUAGES:
        return JSONResponse({"error": f"Unsupported language {language!r}"}, status_code=400)
    mode = form.get("mode", "verbatim")
    if mode not in ("verbatim", "clean"):
        return JSONResponse({"error": f"Unsupported mode {mode!r}"}, status_code=400)
    timestamps = form.get("timestamps") == "1"
    model_key = form.get("model") or DEFAULT_MODEL
    if model_key not in enabled_models:
        return JSONResponse({"error": f"Unknown model {model_key!r}"}, status_code=400)

    data = await upload.read()
    try:
        audio = await asyncio.to_thread(decode_audio, data)
    except ValueError as e:
        return JSONResponse({"error": f"Could not decode audio: {e}"}, status_code=400)
    if len(audio) < SAMPLE_RATE // 10:
        return JSONResponse({"error": "Audio is too short"}, status_code=400)

    await asyncio.to_thread(ensure_model, model_key)
    if form.get("stream") == "1":
        return StreamingResponse(stream_transcription(audio, language, mode, timestamps, model_key),
                                 media_type="application/x-ndjson")
    try:
        result = await asyncio.to_thread(transcribe, audio, language, mode, timestamps, model_key)
    except ModelNotReady as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    result["duration"] = len(audio) / SAMPLE_RATE
    return JSONResponse(result)


async def stream_transcription(audio, language, mode, timestamps, model_key):
    """JSON lines: a "progress" line per chunk with its text and words, then a "result" or an "error" line."""
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def send(msg):
        loop.call_soon_threadsafe(queue.put_nowait, msg)

    def run():
        try:
            result = transcribe(audio, language, mode, timestamps, model_key, on_chunk=lambda done, total, text, words:
                                send({"type": "progress", "done": done, "total": total, "text": text, "words": words}))
            send({"type": "result", **result, "duration": len(audio) / SAMPLE_RATE})
        except Exception as e:  # such as CUDA out of memory: report it instead of cutting the stream off
            send({"type": "error", "error": str(e)})

    threading.Thread(target=run, daemon=True).start()
    while True:
        msg = await queue.get()
        yield json.dumps(msg) + "\n"
        if msg["type"] != "progress":
            return


async def youtube_endpoint(request: Request):
    """Return the audio of a YouTube video; the page then treats it like a chosen file."""
    if not HAS_YTDLP:
        return JSONResponse({"error": "yt-dlp is not installed on the server"}, status_code=404)
    form = await request.form()
    url = str(form.get("url") or "").strip()
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or parts.hostname not in YOUTUBE_HOSTS:
        return JSONResponse({"error": "Not a YouTube URL"}, status_code=400)
    try:
        data, title, ext = await asyncio.to_thread(download_youtube, url)
    except ValueError as e:
        return JSONResponse({"error": f"Could not download: {e}"}, status_code=502)
    return Response(data, media_type="audio/mp4" if ext == "m4a" else f"audio/{ext}",
                    headers={"X-Title": urllib.parse.quote(title)})


# ---------------------------------------------------------------------------
# Live transcription
#
# The model is not a streaming model, but it is fast enough to fake it: the
# browser streams 16 kHz float32 PCM over a WebSocket, a simple energy-based
# voice activity detector splits it into utterances, and the in-progress
# utterance is re-transcribed every ~0.5 s ("partial"). When the speaker
# pauses the utterance is transcribed once more with word timestamps and
# committed ("final"). Utterances that run past MAX_SEGMENT are committed up
# to a word boundary a couple of seconds before the end.
# ---------------------------------------------------------------------------

FRAME = 480                     # 30 ms VAD frames
PREROLL_FRAMES = 17             # keep ~500 ms of audio before speech starts
END_SILENCE = 1.0               # seconds of silence that ends an utterance
MIN_SPEECH = 0.25               # utterances with less speech than this are dropped
PARTIAL_EVERY = 0.3             # seconds of new audio between partial updates
MAX_SEGMENT = 20.0              # force a commit when an utterance gets this long
COMMIT_HOLDBACK = 2.0           # on a forced commit, leave the last N seconds uncommitted
CJK = re.compile(r"[぀-ヿ㐀-鿿]")


def join_words(words):
    out = ""
    for w in words:
        if out and not (CJK.search(w["text"][:1]) and CJK.search(out[-1:])):
            out += " "
        out += w["text"]
    return out


def decapitalize(text):
    """Lowercase the first letter of text that continues an unfinished sentence."""
    first = text.split(" ", 1)[0]
    if len(first) > 1 and first[0].isupper() and first[1:2].islower() and not first.startswith("I'"):
        return text[0].lower() + text[1:]
    return text


class LiveSession:
    def __init__(self, language, mode, model_key):
        self.language, self.mode, self.model_key = language, mode, model_key
        self.pending, self.pending_lock = [], threading.Lock()
        self.carry = np.zeros(0, dtype=np.float32)
        self.total = 0                  # samples seen, absolute timeline
        self.preroll = collections.deque(maxlen=PREROLL_FRAMES)
        self.recent_rms = collections.deque(maxlen=100)
        self.seg = None                 # frames of the current utterance
        self.seg_start = 0              # absolute sample index where it starts
        self.silence = 0                # consecutive silent frames in the utterance
        self.speech = 0                 # speech frames in the utterance
        self.last_partial = 0           # utterance length at the last partial
        self.continuing = False         # utterance continues a sentence cut by a forced commit
        self.stopping = False
        self.finished = False

    def _fix(self, text):
        return decapitalize(text) if self.continuing else text

    def feed(self, samples):
        with self.pending_lock:
            self.pending.append(samples)

    def _is_speech(self, frame):
        rms = float(np.sqrt(np.mean(frame * frame)))
        self.recent_rms.append(rms)
        noise = float(np.percentile(self.recent_rms, 10))
        return rms > max(0.006, noise * 3)

    def _run(self, audio, timestamps):
        return transcribe(audio, self.language, self.mode, timestamps, self.model_key)

    def _commit(self, audio, start_sample):
        """Transcribe a whole utterance with timestamps and emit it as final."""
        if self.speech * FRAME < MIN_SPEECH * SAMPLE_RATE:
            return []
        r = self._run(audio, True)
        offset = start_sample / SAMPLE_RATE
        words = [{"text": w["text"], "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)}
                 for w in r["words"]]
        if not r["text"].strip():
            return []
        if words:
            words[0]["text"] = self._fix(words[0]["text"])
        return [{"type": "final", "text": self._fix(r["text"].strip()), "words": words, "elapsed": r["elapsed"]}]

    def _end_utterance(self):
        # Trailing silence is kept: quiet words can be misread as silence by the VAD
        events = self._commit(np.concatenate(self.seg), self.seg_start)
        self.seg = None
        self.speech = self.silence = self.last_partial = 0
        self.continuing = False
        return events + [{"type": "partial", "text": ""}]

    def _force_commit(self):
        audio = np.concatenate(self.seg)
        r = self._run(audio, True)
        cutoff = len(audio) / SAMPLE_RATE - COMMIT_HOLDBACK
        keep = [w for w in r["words"] if w["end"] <= cutoff]
        events = []
        if keep:
            cut = int(keep[-1]["end"] * SAMPLE_RATE)
            offset = self.seg_start / SAMPLE_RATE
            words = [{"text": w["text"], "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)}
                     for w in keep]
            words[0]["text"] = self._fix(words[0]["text"])
            text = join_words(words)
            events.append({"type": "final", "text": text, "words": words, "elapsed": r["elapsed"]})
            self.continuing = not re.search(r"[.!?。？！]$", text)
        else:
            # Nothing recognisable: drop all but the holdback
            cut = len(audio) - int(COMMIT_HOLDBACK * SAMPLE_RATE)
        rest = audio[cut:]
        self.seg = [rest[i:i + FRAME] for i in range(0, len(rest), FRAME)]
        self.seg_start += cut
        self.last_partial = 0
        return events

    def step(self):
        """Process newly received audio. Runs in a worker thread."""
        with self.pending_lock:
            chunks, self.pending = self.pending, []
        data = np.concatenate([self.carry, *chunks]) if chunks else self.carry
        n = len(data) // FRAME
        events = []
        for i in range(n):
            frame = data[i * FRAME:(i + 1) * FRAME]
            speech = self._is_speech(frame)
            frame_start = self.total
            self.total += FRAME
            if self.seg is None:
                if speech:
                    self.seg = list(self.preroll) + [frame]
                    self.seg_start = frame_start - FRAME * len(self.preroll)
                    self.preroll.clear()
                    self.speech, self.silence = 1, 0
                else:
                    self.preroll.append(frame)
                continue
            self.seg.append(frame)
            if speech:
                self.speech += 1
                self.silence = 0
            else:
                self.silence += 1
                if self.silence * FRAME >= END_SILENCE * SAMPLE_RATE:
                    events += self._end_utterance()
        self.carry = data[n * FRAME:]

        if self.stopping:
            if self.seg is not None:
                events += self._end_utterance()
            self.finished = True
            return events

        if self.seg is not None:
            seg_len = len(self.seg) * FRAME
            if seg_len >= MAX_SEGMENT * SAMPLE_RATE:
                events += self._force_commit()
            elif (seg_len - self.last_partial >= PARTIAL_EVERY * SAMPLE_RATE
                  and self.speech * FRAME >= MIN_SPEECH * SAMPLE_RATE):
                r = self._run(np.concatenate(self.seg), False)
                self.last_partial = seg_len
                events.append({"type": "partial", "text": self._fix(r["text"].strip()), "elapsed": r["elapsed"]})
        return events


async def live_endpoint(ws: WebSocket):
    await ws.accept()
    language = ws.query_params.get("language") or None
    mode = ws.query_params.get("mode", "verbatim")
    model_key = ws.query_params.get("model") or DEFAULT_MODEL
    if (language is not None and language not in LANGUAGES) or mode not in ("verbatim", "clean") \
            or model_key not in enabled_models:
        await ws.close(code=1008, reason="Bad language, mode, or model")
        return
    await asyncio.to_thread(ensure_model, model_key)
    if model_key not in state["models"]:
        await ws.close(code=1011, reason="Model failed to load")
        return
    session = LiveSession(language, mode, model_key)
    closed = asyncio.Event()

    async def receive():
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    session.feed(np.frombuffer(msg["bytes"], dtype=np.float32).copy())
                elif msg.get("text") == "stop":
                    session.stopping = True
                    return
        except WebSocketDisconnect:
            pass
        closed.set()

    receiver = asyncio.create_task(receive())
    try:
        while not closed.is_set():
            events = await asyncio.to_thread(session.step)
            for event in events:
                event["audio_time"] = session.total / SAMPLE_RATE
                await ws.send_json(event)
            if session.finished:
                await ws.send_json({"type": "done", "audio_time": session.total / SAMPLE_RATE})
                await ws.close()
                break
            if not events:
                await asyncio.sleep(0.05)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        receiver.cancel()


@contextlib.asynccontextmanager
async def lifespan(app):
    state["status"][DEFAULT_MODEL] = "waiting"
    if "full" in enabled_models:
        state["status"].update(nano="waiting", full="waiting")

    def preload():
        for key in enabled_models:
            if state["status"][key] == "waiting":
                ensure_model(key)

    threading.Thread(target=preload, daemon=True).start()
    yield


app = Starlette(
    routes=[
        Route("/", homepage),
        Route("/info", info),
        Route("/robots.txt", robots_txt),
        Route("/transcribe", transcribe_endpoint, methods=["POST"]),
        Route("/youtube", youtube_endpoint, methods=["POST"]),
        WebSocketRoute("/live", live_endpoint),
    ],
    lifespan=lifespan,
)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--full", action="store_true",
                        help="Preload the original Nano and Full models for comparison (4.3 GB download for Full)")
    args = parser.parse_args()
    if args.full:
        if "nano" not in enabled_models:
            parser.error("--full requires the Python model dependencies (make install-server-models)")
        enabled_models.append("full")
    uvicorn.run(app, host=args.host, port=args.port)
