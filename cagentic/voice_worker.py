"""The program beside Cagentic that hears and speaks: speech to text and text to speech.

It runs sherpa-onnx (Apache 2.0), a C library that `voice_files` downloads with its models, through
ctypes. A process of its own, and one each for the ears and the mouth:

- a fault in a library that isn't ours ends this process and not the app;
- its gigabyte of memory is free again the moment voice chat ends;
- it goes on listening while it speaks, which is what makes interrupting possible.

It uses the processor only. The graphics card belongs to the model that answers.

The app writes requests to our standard input and reads the answers from our output, one answer for
each, in order. Both are two lengths, a JSON object and raw 32-bit samples (`send`, `receive`).
When the app is gone the input ends, and so do we.

The structures are those of sherpa-onnx 2.0.4 and change with its versions: `voice_files` names the
one version this was written for, by its checksum.
"""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
from ctypes import POINTER, c_char_p, c_float, c_int32, c_int64, c_void_p
from pathlib import Path
from typing import IO, Any

FLAG = "--voice-worker"
RATE = 16000  # what the recogniser was trained on, and what the page sends
_LENGTHS = struct.Struct("<II")
_MOST = 64 * 1024 * 1024


def send(to: IO[bytes], about: dict, samples: bytes = b"") -> None:
    head = json.dumps(about).encode("utf-8")
    to.write(_LENGTHS.pack(len(head), len(samples)) + head + samples)
    to.flush()


def receive(source: IO[bytes]) -> tuple[dict, bytes]:
    """The next message, or EOFError when there is nobody on the other side any more."""
    lengths = source.read(_LENGTHS.size)
    if len(lengths) < _LENGTHS.size:
        raise EOFError
    head, samples = _LENGTHS.unpack(lengths)
    if max(head, samples) > _MOST:
        raise EOFError  # something printed into it, and where the next one begins is anyone's guess
    raw = source.read(head + samples)
    if len(raw) < head + samples:
        raise EOFError
    return json.loads(raw[:head]), raw[head:]


# ------------------------------------------------------------------- the library ----


def _structure(name: str, *members: Any) -> type[ctypes.Structure]:
    """("text", "a b") is two strings; a type stands for itself."""
    fields: list[tuple[str, Any]] = []
    for kind, names in members:
        fields += [(each, c_char_p if kind == "text" else kind) for each in names.split()]
    return type(name, (ctypes.Structure,), {"_fields_": fields})


def _texts(count: int) -> Any:
    """The settings of a kind of model that we don't use, all of them strings."""
    return c_char_p * count


_Vad = _structure(
    "Vad",
    ("text", "model"),
    (c_float, "threshold min_silence min_speech"),
    (c_int32, "window"),
    (c_float, "max_speech"),
)
_VadConfig = _structure(
    "VadConfig",
    (_Vad, "silero"),
    (c_int32, "rate threads"),
    ("text", "provider"),
    (c_int32, "debug"),
    (_Vad, "ten"),
)
_Segment = _structure(
    "Segment", (c_int64, "start"), (POINTER(c_float), "samples"), (c_int32, "count")
)

_Whisper = _structure("Whisper", (_texts(4), "a"), (c_int32, "b c d"))
_Sense = _structure("Sense", (_texts(2), "a"), (c_int32, "b"))
_Canary = _structure("Canary", (_texts(4), "a"), (c_int32, "b"))
_Nano = _structure(
    "Nano",
    (_texts(6), "a"),
    (c_int32, "b"),
    (c_float, "c d"),
    (c_int32, "e"),
    ("text", "f"),
    (c_int32, "g"),
    ("text", "h"),
)
_Qwen = _structure(
    "Qwen", (_texts(4), "a"), (c_int32, "b c"), (c_float, "d e"), (c_int32, "f"), ("text", "g")
)
_Cohere = _structure("Cohere", (_texts(3), "a"), (c_int32, "b c"))
_HearModel = _structure(
    "HearModel",
    ("text", "encoder decoder joiner"),
    (_texts(2), "paraformer_nemo"),
    (_Whisper, "whisper"),
    ("text", "tdnn tokens"),
    (c_int32, "threads debug"),
    ("text", "provider type unit bpe telespeech"),
    (_Sense, "sense"),
    (_texts(5), "moonshine"),
    (_texts(2), "fire_red"),
    (_texts(2), "dolphin_zipformer"),
    (_Canary, "canary"),
    (_texts(3), "wenet_omnilingual_medasr"),
    (_Nano, "nano"),
    (_texts(1), "fire_red_ctc"),
    (_Qwen, "qwen"),
    (_Cohere, "cohere"),
    (_texts(2), "w2v_kaldi"),
)
_HearConfig = _structure(
    "HearConfig",
    (c_int32, "rate features"),
    (_HearModel, "model"),
    ("text", "lm"),
    (c_float, "lm_scale"),
    ("text", "decoding"),
    (c_int32, "paths"),
    ("text", "hotwords"),
    (c_float, "hotwords_score"),
    ("text", "fsts fars"),
    (c_float, "blank_penalty"),
    (_texts(3), "homophones"),
    ("text", "graph"),
    (c_int32, "max_active"),
)
_Result = _structure("Result", ("text", "text"))  # its first member is all that is read

_Vits = _structure("Vits", (_texts(4), "a"), (c_float, "b c d"), ("text", "e"))
_Matcha = _structure("Matcha", (_texts(5), "a"), (c_float, "b c"), ("text", "d"))
_Kokoro = _structure("Kokoro", (_texts(4), "a"), (c_float, "b"), (_texts(3), "c"))
_Kitten = _structure("Kitten", (_texts(4), "a"), (c_float, "b"), ("text", "c"))
_Zip = _structure("Zip", (_texts(6), "a"), (c_float, "b c d e"))
_Pocket = _structure("Pocket", (_texts(7), "a"), (c_int32, "b"))
_Supertonic = _structure(
    "Supertonic", ("text", "duration encoder estimator vocoder about letters voices")
)
_SpeakConfig = _structure(
    "SpeakConfig",
    (_Vits, "vits"),
    (c_int32, "threads debug"),
    ("text", "provider"),
    (_Matcha, "matcha"),
    (_Kokoro, "kokoro"),
    (_Kitten, "kitten"),
    (_Zip, "zip"),
    (_Pocket, "pocket"),
    (_Supertonic, "supertonic"),
    ("text", "fsts"),
    (c_int32, "sentences"),
    ("text", "fars"),
    (c_float, "silence"),
)
_How = _structure(
    "How",
    (c_float, "silence speed"),
    (c_int32, "voice"),
    (c_void_p, "reference"),
    (c_int32, "reference_count reference_rate"),
    ("text", "reference_text"),
    (c_int32, "steps"),
    ("text", "extra"),
    (c_void_p, "phonemes phoneme_counts"),
    (c_int32, "phoneme_sentences"),
    (c_void_p, "tokens token_counts"),
    (c_int32, "token_sentences"),
)
_Audio = _structure("Audio", (POINTER(c_float), "samples"), (c_int32, "count rate"))

# name: what it returns, what it takes
_CALLS: dict[str, tuple[Any, list[Any]]] = {
    "CreateVoiceActivityDetector": (c_void_p, [POINTER(_VadConfig), c_float]),
    "VoiceActivityDetectorAcceptWaveform": (None, [c_void_p, c_void_p, c_int32]),
    "VoiceActivityDetectorEmpty": (c_int32, [c_void_p]),
    "VoiceActivityDetectorDetected": (c_int32, [c_void_p]),
    "VoiceActivityDetectorFront": (POINTER(_Segment), [c_void_p]),
    "VoiceActivityDetectorPop": (None, [c_void_p]),
    "VoiceActivityDetectorReset": (None, [c_void_p]),
    "DestroySpeechSegment": (None, [POINTER(_Segment)]),
    "CreateOfflineRecognizer": (c_void_p, [POINTER(_HearConfig)]),
    "CreateOfflineStream": (c_void_p, [c_void_p]),
    "AcceptWaveformOffline": (None, [c_void_p, c_int32, c_void_p, c_int32]),
    "DecodeOfflineStream": (None, [c_void_p, c_void_p]),
    "GetOfflineStreamResult": (POINTER(_Result), [c_void_p]),
    "DestroyOfflineRecognizerResult": (None, [POINTER(_Result)]),
    "DestroyOfflineStream": (None, [c_void_p]),
    "CreateOfflineTts": (c_void_p, [POINTER(_SpeakConfig)]),
    "OfflineTtsGenerateWithConfig": (
        POINTER(_Audio),
        [c_void_p, c_char_p, POINTER(_How), c_void_p, c_void_p],
    ),
    "DestroyOfflineTtsGeneratedAudio": (None, [POINTER(_Audio)]),
}


class _Library:
    def __init__(self, folder: Path, names: list[str]) -> None:
        # By their whole paths and in this order. Windows has an old onnxruntime.dll of its own, and
        # the one that is loaded already is the one that the second library gets.
        loaded = [ctypes.CDLL(str(folder / name), mode=ctypes.RTLD_GLOBAL) for name in names]
        for name, (gives, takes) in _CALLS.items():
            call = getattr(loaded[-1], "SherpaOnnx" + name)
            call.restype, call.argtypes = gives, takes
            setattr(self, name, call)

    def __getattr__(self, name: str) -> Any:  # the calls above, for mypy
        raise AttributeError(name)


def _threads() -> int:
    """Half of the processor and no more than four: the model that answers may need the rest."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


# Seconds from before somebody was noticed. Without them a short word had lost its beginning, and
# nothing at all was understood of a "Stop." now and then.
_BEFORE = 0.3


class Ears:
    """Tells when somebody speaks, and what they said once they pause."""

    def __init__(self, library: Any) -> None:
        self._lib = library
        vad = _VadConfig(rate=RATE, threads=1, provider=b"cpu")
        # Quicker to hear than its makers set it (0.5, and 0.2 seconds): that missed "Stop."
        vad.silero = _Vad(b"silero_vad_v5.onnx", 0.35, 0.4, 0.1, 512, 20.0)
        self._vad = library.CreateVoiceActivityDetector(ctypes.byref(vad), 60.0)
        config = _HearConfig(rate=RATE, features=80, decoding=b"greedy_search", paths=4)
        model = config.model
        model.encoder, model.decoder = b"encoder.int8.onnx", b"decoder.int8.onnx"
        model.joiner, model.tokens = b"joiner.int8.onnx", b"tokens.txt"
        model.threads, model.provider, model.type = _threads(), b"cpu", b"nemo_transducer"
        self._ear = library.CreateOfflineRecognizer(ctypes.byref(config))
        if not self._vad or not self._ear:
            raise RuntimeError("the speech recognition could not be loaded")
        self._sound, self._since = bytearray(), 0  # what came last, and where that begins
        self._words(bytes(RATE * 4))  # the first one takes longer, so that is over with

    def answer(self, asked: dict, samples: bytes) -> tuple[dict, bytes]:
        lib = self._lib
        if asked.get("afresh"):
            lib.VoiceActivityDetectorReset(self._vad)
            while not lib.VoiceActivityDetectorEmpty(self._vad):
                lib.VoiceActivityDetectorPop(self._vad)
            self._sound, self._since = bytearray(), 0
        self._sound += samples
        lib.VoiceActivityDetectorAcceptWaveform(self._vad, samples, len(samples) // 4)
        said = []
        while not lib.VoiceActivityDetectorEmpty(self._vad):
            part = lib.VoiceActivityDetectorFront(self._vad)
            start, count = part.contents.start, part.contents.count
            said.append(
                self._words(
                    self._before(start) + ctypes.string_at(part.contents.samples, count * 4)
                )
            )
            self._forget(start + count)
            lib.DestroySpeechSegment(part)
            lib.VoiceActivityDetectorPop(self._vad)
        talking = bool(lib.VoiceActivityDetectorDetected(self._vad))
        # The longest turn is cut at 20 seconds, so nothing older is asked for.
        self._forget(self._since + len(self._sound) // 4 - 25 * RATE)
        return {"talking": talking, "said": said}, b""

    def _before(self, start: int) -> bytes:
        """The moment before sample *start*, but nothing that was understood already."""
        end = max(0, start - self._since)
        return bytes(self._sound[max(0, end - int(_BEFORE * RATE)) * 4 : end * 4])

    def _forget(self, until: int) -> None:
        if until > self._since:
            del self._sound[: (until - self._since) * 4]
            self._since = until

    def _words(self, samples: bytes) -> str:
        lib, stream = self._lib, self._lib.CreateOfflineStream(self._ear)
        lib.AcceptWaveformOffline(stream, RATE, samples, len(samples) // 4)
        lib.DecodeOfflineStream(self._ear, stream)
        result = lib.GetOfflineStreamResult(stream)
        text = (result.contents.text or b"").decode("utf-8", "replace").strip()
        lib.DestroyOfflineRecognizerResult(result)
        lib.DestroyOfflineStream(stream)
        return text


class Mouth:
    def __init__(self, library: Any) -> None:
        self._lib = library
        config = _SpeakConfig(threads=_threads(), provider=b"cpu", sentences=1, silence=0.2)
        config.supertonic = _Supertonic(
            b"duration_predictor.int8.onnx",
            b"text_encoder.int8.onnx",
            b"vector_estimator.int8.onnx",
            b"vocoder.int8.onnx",
            b"tts.json",
            b"unicode_indexer.bin",
            b"voice.bin",
        )
        self._mouth = library.CreateOfflineTts(ctypes.byref(config))
        if not self._mouth:
            raise RuntimeError("the voice could not be loaded")
        self.answer({"text": "Hello."}, b"")

    def answer(self, asked: dict, samples: bytes) -> tuple[dict, bytes]:
        how = _How(
            silence=0.2,
            speed=float(asked.get("speed") or 1.0),
            voice=int(asked.get("voice") or 0),
            steps=5,
            extra=json.dumps({"lang": asked.get("lang") or "en"}).encode(),
        )
        text = str(asked.get("text") or "").encode("utf-8")
        audio = self._lib.OfflineTtsGenerateWithConfig(
            self._mouth, text, ctypes.byref(how), None, None
        )
        if not audio:
            return {"rate": 0}, b""
        made = audio.contents
        sound = ctypes.string_at(made.samples, made.count * 4) if made.count > 0 else b""
        rate = made.rate
        self._lib.DestroyOfflineTtsGeneratedAudio(audio)
        return {"rate": rate}, sound


def main(args: list[str]) -> int:
    """*args*: "ears" or "mouth", the folder with everything in it, and the libraries to load."""
    job, folder, *libraries = args
    source, answers = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    # The library prints to standard output now and then, in the middle of our answers.
    os.dup2(2, 1)
    # Its files are named without the folder: on Windows it can't open one in a folder with a
    # letter that the system's old code page doesn't have, and the folder has the person's name.
    os.chdir(folder)
    try:
        library = _Library(Path(folder), libraries)
        worker = Ears(library) if job == "ears" else Mouth(library)
    except Exception as exc:
        send(answers, {"error": f"{type(exc).__name__}: {exc}"})
        return 1
    send(answers, {"ready": True})
    while True:
        try:
            asked, samples = receive(source)
        except EOFError:
            return 0
        try:
            reply, sound = worker.answer(asked, samples)
        except Exception as exc:
            reply, sound = {"error": f"{type(exc).__name__}: {exc}"}, b""
        send(answers, reply, sound)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
