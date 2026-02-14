#!/usr/bin/env python3
"""
Live speech-to-text from microphone, with optional Ollama integration.

Examples:
  python speech_to_text.py
  python speech_to_text.py --model small.en --phrase-seconds 4
  python speech_to_text.py --ollama-model llama3.2
  python speech_to_text.py --ollama-model mistral --ollama-system "You are concise." 
"""

from __future__ import annotations

import argparse
import json
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib import error, request

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


@dataclass
class Config:
    whisper_model: str
    device: Optional[int]
    samplerate: int
    channels: int
    phrase_seconds: float
    max_phrase_seconds: float
    silence_seconds: float
    vad_rms_threshold: float
    min_chars: int
    ollama_model: Optional[str]
    ollama_url: str
    ollama_system: Optional[str]
    ollama_timeout: int
    start_ollama: bool
    pull_ollama_model: bool
    ollama_bin: str
    language: Optional[str]
    compute_type: str
    beam_size: int


class MicRecorder:
    """Collect fixed-duration PCM chunks from microphone."""

    def __init__(self, samplerate: int, channels: int, device: Optional[int] = None):
        self.samplerate = samplerate
        self.channels = channels
        self.device = device
        self.audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self._stop = threading.Event()
        self.stream: Optional[sd.InputStream] = None

    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"[audio status] {status}", file=sys.stderr)
        self.audio_q.put(indata.copy())

    def start(self) -> None:
        # Smaller blocks let us detect end-of-speech instead of cutting at fixed windows.
        blocksize = int(self.samplerate * 0.25)
        self.stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="int16",
            blocksize=blocksize,
            callback=self._callback,
            device=self.device,
        )
        self.stream.start()

    def stop(self) -> None:
        self._stop.set()
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def chunks(self):
        while not self._stop.is_set():
            try:
                chunk = self.audio_q.get(timeout=0.2)
                yield chunk
            except queue.Empty:
                continue


def write_wav(path: Path, pcm: np.ndarray, samplerate: int, channels: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # int16
        wf.setframerate(samplerate)
        wf.writeframes(pcm.tobytes())


def transcribe_chunk(model: WhisperModel, wav_path: Path, language: Optional[str], beam_size: int) -> str:
    segments, _ = model.transcribe(str(wav_path), language=language, beam_size=beam_size, vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text


def chunk_rms(chunk: np.ndarray) -> float:
    pcm = chunk.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(np.square(pcm))))


def ollama_generate_stream(prompt: str, cfg: Config):
    payload = {
        "model": cfg.ollama_model,
        "prompt": prompt,
        "stream": True,
    }
    if cfg.ollama_system:
        payload["system"] = cfg.ollama_system

    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        cfg.ollama_url.rstrip("/") + "/api/generate",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=cfg.ollama_timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line:
                    continue
                parsed = json.loads(line)
                chunk = parsed.get("response") or ""
                if chunk:
                    yield chunk
                if parsed.get("done"):
                    break
    except error.HTTPError as e:
        yield f"[ollama http error {e.code}] {e.reason}"
    except Exception as e:
        yield f"[ollama error] {e}"


def get_ollama_models(cfg: Config) -> tuple[bool, set[str], str]:
    req = request.Request(cfg.ollama_url.rstrip("/") + "/api/tags", method="GET")
    try:
        with request.urlopen(req, timeout=10) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return False, set(), f"Cannot reach Ollama at {cfg.ollama_url}: {e}"

    names = set()
    for item in parsed.get("models", []):
        name = item.get("name")
        if name:
            names.add(name)
    return True, names, "Ollama is reachable."


def check_ollama(cfg: Config) -> tuple[bool, str]:
    ok, names, msg = get_ollama_models(cfg)
    if not ok:
        return False, msg

    if cfg.ollama_model and names:
        requested = cfg.ollama_model.strip().lower()
        available = {n.strip().lower() for n in names}
        # Accept exact match, explicit :tag, or default :latest style names.
        model_ok = (
            requested in available
            or f"{requested}:latest" in available
            or any(n.split(":", 1)[0] == requested for n in available)
        )
        if not model_ok:
            pretty = ", ".join(sorted(names))
            return (
                False,
                f"Model '{cfg.ollama_model}' not found in Ollama. Available: {pretty}. "
                f"Run: ollama pull {cfg.ollama_model}",
            )
    return True, msg


class OllamaProcessManager:
    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None
        self.started_here = False

    def ensure_running(self, cfg: Config) -> tuple[bool, str]:
        ok, _, _ = get_ollama_models(cfg)
        if ok:
            return True, "Ollama already running."
        if not cfg.start_ollama:
            return False, (
                f"Ollama is not running at {cfg.ollama_url}. "
                "Start it manually or pass --start-ollama."
            )

        try:
            self.proc = subprocess.Popen(
                [cfg.ollama_bin, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self.started_here = True
        except FileNotFoundError:
            return False, f"Cannot find '{cfg.ollama_bin}' in PATH."
        except Exception as e:
            return False, f"Failed to start Ollama: {e}"

        deadline = time.time() + 20
        while time.time() < deadline:
            ok, _, _ = get_ollama_models(cfg)
            if ok:
                return True, "Started Ollama server."
            time.sleep(0.4)
        return False, "Started Ollama process, but API did not become ready within 20s."

    def pull_model_if_needed(self, cfg: Config) -> tuple[bool, str]:
        if not cfg.ollama_model:
            return True, ""
        ok, names, msg = get_ollama_models(cfg)
        if not ok:
            return False, msg
        requested = cfg.ollama_model.strip().lower()
        available = {n.strip().lower() for n in names}
        model_ok = (
            requested in available
            or f"{requested}:latest" in available
            or any(n.split(":", 1)[0] == requested for n in available)
        )
        if model_ok:
            return True, ""
        if not cfg.pull_ollama_model:
            return False, f"Model '{cfg.ollama_model}' is missing. Run: {cfg.ollama_bin} pull {cfg.ollama_model}"
        print(f"Pulling Ollama model: {cfg.ollama_model}")
        try:
            subprocess.run([cfg.ollama_bin, "pull", cfg.ollama_model], check=True)
            return True, ""
        except Exception as e:
            return False, f"Failed to pull model '{cfg.ollama_model}': {e}"

    def shutdown(self) -> None:
        if self.started_here and self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Live speech-to-text with optional Ollama handoff")
    p.add_argument("--model", default="base.en", help="Whisper model name/path (default: base.en)")
    p.add_argument("--compute-type", default="int8", help="faster-whisper compute type (default: int8)")
    p.add_argument("--beam-size", type=int, default=1, help="Whisper beam size (default: 1)")
    p.add_argument("--language", default=None, help="Optional language code, e.g. en")
    p.add_argument("--samplerate", type=int, default=16000, help="Input sample rate (default: 16000)")
    p.add_argument("--channels", type=int, default=1, help="Input channels (default: 1)")
    p.add_argument("--phrase-seconds", type=float, default=3.0, help="Deprecated: kept for compatibility")
    p.add_argument("--max-phrase-seconds", type=float, default=20.0, help="Max seconds per utterance (default: 20)")
    p.add_argument("--silence-seconds", type=float, default=0.9, help="Silence needed to end utterance (default: 0.9)")
    p.add_argument(
        "--vad-rms-threshold",
        type=float,
        default=0.012,
        help="Speech detection RMS threshold in [0..1] (default: 0.012)",
    )
    p.add_argument("--min-chars", type=int, default=2, help="Ignore tiny transcripts (default: 2 chars)")
    p.add_argument("--device", type=int, default=None, help="Input device index (see --list-devices)")
    p.add_argument("--list-devices", action="store_true", help="List audio input/output devices and exit")

    p.add_argument("--ollama", action="store_true", help="Enable Ollama using default model llama3.2")
    p.add_argument("--ollama-model", default=None, help="If set, send transcript to this Ollama model")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama base URL")
    p.add_argument("--ollama-system", default=None, help="Optional system prompt for Ollama")
    p.add_argument("--ollama-timeout", type=int, default=120, help="Ollama request timeout seconds")
    p.add_argument(
        "--start-ollama",
        action="store_true",
        help="Auto-start 'ollama serve' if not already running",
    )
    p.add_argument(
        "--pull-ollama-model",
        action="store_true",
        help="Auto-pull model if missing in Ollama",
    )
    p.add_argument("--ollama-bin", default="ollama", help="Ollama CLI binary path/name")

    args = p.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        raise SystemExit(0)

    ollama_model = args.ollama_model or ("llama3.2" if args.ollama else None)

    return Config(
        whisper_model=args.model,
        device=args.device,
        samplerate=args.samplerate,
        channels=args.channels,
        phrase_seconds=args.phrase_seconds,
        max_phrase_seconds=args.max_phrase_seconds,
        silence_seconds=args.silence_seconds,
        vad_rms_threshold=args.vad_rms_threshold,
        min_chars=args.min_chars,
        ollama_model=ollama_model,
        ollama_url=args.ollama_url,
        ollama_system=args.ollama_system,
        ollama_timeout=args.ollama_timeout,
        start_ollama=args.start_ollama,
        pull_ollama_model=args.pull_ollama_model,
        ollama_bin=args.ollama_bin,
        language=args.language,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
    )


def main() -> int:
    cfg = parse_args()

    print(f"Loading Whisper model: {cfg.whisper_model} (compute_type={cfg.compute_type})")
    print("First run may download model files from Hugging Face. This can take a few minutes.")
    try:
        model = WhisperModel(cfg.whisper_model, compute_type=cfg.compute_type)
    except KeyboardInterrupt:
        print("Model download/loading interrupted. Re-run and let it finish.", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"Failed to load Whisper model: {e}", file=sys.stderr)
        print(
            "Check internet access, or use a local model path with --model /path/to/model",
            file=sys.stderr,
        )
        return 1

    recorder = MicRecorder(
        samplerate=cfg.samplerate,
        channels=cfg.channels,
        device=cfg.device,
    )

    stop = False

    def _handle_sigint(sig, frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _handle_sigint)

    print("Listening... Press Ctrl+C to stop.")
    ollama_mgr = OllamaProcessManager()
    if cfg.ollama_model:
        ok, msg = ollama_mgr.ensure_running(cfg)
        if not ok:
            print(msg, file=sys.stderr)
            return 1
        if msg:
            print(msg)
        ok, msg = ollama_mgr.pull_model_if_needed(cfg)
        if not ok:
            print(msg, file=sys.stderr)
            return 1
        ok, msg = check_ollama(cfg)
        if not ok:
            print(msg, file=sys.stderr)
            return 1
        print(f"Ollama mode enabled -> {cfg.ollama_model}")

    recorder.start()

    try:
        active_chunks: list[np.ndarray] = []
        speaking = False
        silence_accum = 0.0
        block_seconds = 0.25

        while not stop:
            for chunk in recorder.chunks():
                if stop:
                    break
                is_voice = chunk_rms(chunk) >= cfg.vad_rms_threshold

                if is_voice:
                    speaking = True
                    silence_accum = 0.0
                    active_chunks.append(chunk)
                elif speaking:
                    active_chunks.append(chunk)
                    silence_accum += block_seconds
                else:
                    continue

                total_seconds = sum(c.shape[0] for c in active_chunks) / float(cfg.samplerate)
                should_flush = False
                if speaking and silence_accum >= cfg.silence_seconds:
                    should_flush = True
                if total_seconds >= cfg.max_phrase_seconds:
                    should_flush = True

                if not should_flush:
                    continue

                pcm = np.concatenate(active_chunks, axis=0)
                active_chunks = []
                speaking = False
                silence_accum = 0.0

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    wav_path = Path(tmp.name)

                try:
                    write_wav(wav_path, pcm, cfg.samplerate, cfg.channels)
                    text = transcribe_chunk(model, wav_path, cfg.language, cfg.beam_size)
                finally:
                    try:
                        wav_path.unlink(missing_ok=True)
                    except Exception:
                        pass

                if len(text) < cfg.min_chars:
                    continue

                ts = time.strftime("%H:%M:%S")
                print(f"[{ts}] You: {text}")

                if cfg.ollama_model:
                    print(f"[{ts}] Ollama: ", end="", flush=True)
                    for chunk_text in ollama_generate_stream(text, cfg):
                        print(chunk_text, end="", flush=True)
                    print()

    finally:
        recorder.stop()
        ollama_mgr.shutdown()

    print("Stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
