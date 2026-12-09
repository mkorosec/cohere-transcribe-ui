"""Native CPU inference for Earshot's 4-bit Cohere Transcribe 2 Nano export.

The mel filters and the preprocessing, decoding, and alignment algorithms are
based on Earshot by Robert Wittams (Apache 2.0, see earshot_assets/LICENSE).
"""

from pathlib import Path
import unicodedata

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MODEL_ID = "rjwittams/cohere-transcribe-2-nano-onnx-q4"
MODEL_REVISION = "9cc0018099d977756fb517f2f03c118a7661b661"
TOKENIZER_ID = "CohereLabs/cohere-transcribe-2.0-nano"
TOKENIZER_REVISION = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
SAMPLE_RATE = 16_000
HOP = 160
WINDOW = np.hanning(400).astype(np.float32)
MAX_TOKENS = 512
EOS = 3


def download_assets():
    from huggingface_hub import snapshot_download

    model = snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                              allow_patterns=["encoder.onnx*", "decoder.onnx*", "align.onnx*"])
    tokenizer = snapshot_download(TOKENIZER_ID, revision=TOKENIZER_REVISION,
                                  allow_patterns=["tokenizer.json", "alignment_tokenizer/tokenizer.json"])
    return Path(model), Path(tokenizer)


def split_audio(audio):
    """Split at the quietest 100 ms window in the last five seconds of each 35-second chunk."""
    start = 0
    while len(audio) - start > 35 * SAMPLE_RATE:
        search = start + 30 * SAMPLE_RATE
        window = SAMPLE_RATE // 10
        tail = audio[search:start + 35 * SAMPLE_RATE].reshape(-1, window)
        stop = search + int(np.argmin(np.sum(tail * tail, axis=1))) * window
        yield start, audio[start:stop]
        start = stop
    yield start, audio[start:]


def log_mel(audio, filters):
    # The model's last STFT frame is masked out. Pad the ends before centering each window.
    emphasized = audio.copy()
    emphasized[1:] -= np.float32(0.97) * audio[:-1]
    padded = np.pad(emphasized, len(WINDOW) // 2)
    frames = sliding_window_view(padded, len(WINDOW))[::HOP][:len(audio) // HOP]
    spectra = np.fft.rfft(frames * WINDOW, n=512)
    power = (spectra.real ** 2 + spectra.imag ** 2).astype(np.float32)
    mel = np.log(np.einsum("fb,mb->fm", power, filters) + np.float32(2**-24))
    mel -= mel.mean(axis=0)
    mel /= mel.std(axis=0, ddof=1) + np.float32(1e-5)
    return mel[None]


def forced_alignment(scores, labels):
    """Find a CTC path from one blank or label to the next, with optional blank skips."""
    blank = len(labels)
    states = np.full(2 * blank + 1, blank)
    states[1::2] = np.arange(blank)
    can_skip = np.zeros(len(states), dtype=bool)
    can_skip[3::2] = labels[1:] != labels[:-1]
    alpha = np.full(len(states), -np.inf)
    alpha[:2] = scores[0, states[:2]]
    back = np.zeros((len(scores), len(states)), dtype=np.uint8)
    for frame, score in enumerate(scores[1:], 1):
        advance = np.pad(alpha[:-1], (1, 0), constant_values=-np.inf)
        skip = np.pad(alpha[:-2], (2, 0), constant_values=-np.inf)
        choices = np.stack((alpha, advance, np.where(can_skip, skip, -np.inf)))
        back[frame] = choices.argmax(axis=0)
        alpha = choices.max(axis=0) + score[states]

    state = len(states) - (2 if alpha[-2] > alpha[-1] else 1)
    if not np.isfinite(alpha[state]):
        return None
    path = np.empty(len(scores), dtype=np.int32)
    for frame in range(len(scores) - 1, -1, -1):
        path[frame] = states[state]
        state -= int(back[frame, state])
    edges = np.r_[0, np.flatnonzero(path[1:] != path[:-1]) + 1, len(path)]
    return [(start, end) for start, end in zip(edges, edges[1:]) if path[start] != blank]


def refine_boundaries(scores, anchors):
    """Refine CTC anchors with the boundary head while keeping words in order."""
    scores = np.concatenate((scores, scores[-1:]))
    positions = previous = None
    steps = []
    for index, anchor in enumerate(anchors.ravel()):
        kind = index % 2
        start = max(0, anchor - 48)
        stop = min(len(scores), anchor + 49)
        candidates = np.arange(start, stop)
        current = scores[candidates, kind] - 0.05 * abs(candidates - anchor)
        if previous is not None:
            # End boundaries must follow their starts by at least 60 ms.
            reachable = positions[None, :] <= candidates[:, None] - 6 * kind
            paths = np.where(reachable, previous, -np.inf)
            back = paths.argmax(axis=1)
            current += paths.max(axis=1)
        else:
            back = None
        if not np.isfinite(current).any():
            return anchors
        steps.append((candidates, back))
        positions, previous = candidates, current

    index = int(previous.argmax())
    boundaries = []
    for candidates, back in reversed(steps):
        boundaries.append(candidates[index])
        if back is not None:
            index = back[index]
    return np.array(boundaries[::-1]).reshape(-1, 2)


class EarshotNano:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model, tokenizer = download_assets()
        self.tokenizer = Tokenizer.from_file(str(tokenizer / "tokenizer.json"))
        self.alignment_tokenizer = Tokenizer.from_file(str(tokenizer / "alignment_tokenizer/tokenizer.json"))
        self.blank = self.alignment_tokenizer.token_to_id("▁")
        self.filters = np.fromfile(Path(__file__).with_name("earshot_assets") / "mel_filters.bin",
                                   dtype="<f4").reshape(128, 257)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.encoder, self.decoder, self.align = (
            ort.InferenceSession(str(model / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
            for name in ("encoder", "decoder", "align")
        )
        self.cache_names = [i.name for i in self.decoder.get_inputs() if i.name.startswith("past_")]
        self.cache_outputs = [name.replace("past_", "present_", 1) for name in self.cache_names]
        self.empty_cache = {
            i.name: np.zeros((1, i.shape[1], 0, i.shape[3]), dtype=np.float32)
            for i in self.decoder.get_inputs() if i.name in self.cache_names
        }
        total_length = next(i for i in self.decoder.get_inputs() if i.name == "total_seq_len")
        self.total_length_shape = () if not total_length.shape else (1,)

    def decode(self, cross_k, cross_v, language, mode):
        prompt = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", f"<|{mode}|>"]
        if language:
            prompt.append(f"<|{language}|>")
        ids = np.array([[self.tokenizer.token_to_id(piece) for piece in prompt]], dtype=np.int64)
        feed = {"cross_k": cross_k, "cross_v": cross_v, **self.empty_cache}
        tokens = []
        length = 0
        for _ in range(MAX_TOKENS - len(prompt)):
            length += ids.shape[1]
            feed.update(input_ids=ids, seqlens_k=np.array([length - 1], dtype=np.int32),
                        total_seq_len=np.full(self.total_length_shape, length, dtype=np.int32))
            logits, *cache = self.decoder.run(["logits", *self.cache_outputs], feed)
            token = int(logits.argmax())
            if token == EOS:
                break
            tokens.append(token)
            feed.update(zip(self.cache_names, cache))
            ids = np.array([[token]], dtype=np.int64)
        return tokens

    def timestamp_words(self, text, tokens, language, features, h_ts, h_wb):
        if language in {"ja", "zh"}:
            # Keep byte-fallback characters intact by splitting the decoded text
            # into tokenizer pieces and grouping consecutive bytes.
            words, pending = [], []
            for token in tokens:
                pending.append(token)
                word = self.tokenizer.decode(pending)
                if word.endswith("\ufffd"):
                    continue
                if word.strip():
                    words.append(word.strip())
                pending.clear()
        else:
            words = unicodedata.normalize("NFKC", text).split()
        labeled = []
        for word in words:
            normalized = unicodedata.normalize("NFKC", word).casefold()
            labels = self.alignment_tokenizer.encode(normalized, add_special_tokens=False).ids
            labels = [label for label in labels if label != self.blank]
            if labels:
                labeled.append((word, labels))
        if not labeled:
            return []
        labels = np.array([label for _, sequence in labeled for label in sequence], dtype=np.int64)
        ctc, boundary = self.align.run(["ctc", "boundary"], {
            "h_ts": h_ts, "h_wb": h_wb, "features": features, "labels": labels,
        })
        ctc = ctc.reshape(-1, len(labels) + 1)
        boundary = boundary.reshape(-1, 2)[:features.shape[1]]
        required = len(labels) + np.count_nonzero(labels[1:] == labels[:-1])
        split = 2 if required > len(ctc) else 1
        if required > len(ctc) * split:
            return []
        spans = forced_alignment(np.repeat(ctc, split, axis=0), labels)
        if spans is None:
            return []
        starts = np.cumsum([0, *(len(sequence) for _, sequence in labeled)])
        anchors = np.array([(spans[a][0], spans[b - 1][1]) for a, b in zip(starts, starts[1:])])
        anchors = np.minimum(anchors * (8 // split), len(boundary))
        timings = refine_boundaries(boundary, anchors)
        return [{"text": word, "start": int(start) / 100, "end": int(end) / 100}
                for (word, _), (start, end) in zip(labeled, timings)]

    def transcribe_chunk(self, audio, language, mode, timestamps):
        if len(audio) < 2 * HOP:
            return "", []
        features = log_mel(audio, self.filters)
        names = ["cross_k", "cross_v", "h_ts", "h_wb"] if timestamps else ["cross_k", "cross_v"]
        cross_k, cross_v, *alignment = self.encoder.run(names, {"features": features})
        tokens = self.decode(cross_k, cross_v, language, mode)
        if language is None and tokens:
            first = self.tokenizer.id_to_token(tokens[0])
            if first.startswith("<|") and first.endswith("|>") and len(first) == 6:
                language = first[2:-2]
                tokens = tokens[1:]
        text = self.tokenizer.decode(tokens).strip()
        words = self.timestamp_words(text, tokens, language, features, *alignment) if timestamps and text else []
        return text, words
