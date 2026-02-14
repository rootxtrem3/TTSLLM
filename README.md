# Live Speech-to-Text with Ollama

A real-time microphone transcription tool in Python using `faster-whisper`, with optional live streamed responses from Ollama.

## Features

- Live speech-to-text from your microphone
- End-of-speech detection (pause-based, not rigid fixed windows)
- Optional Ollama integration with streamed token output
- Optional auto-start and auto-stop for `ollama serve`
- Optional auto-pull for missing Ollama models

## Quick Start

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run transcription only

```bash
python speech_to_text.py
```

### 4. Run with Ollama

```bash
python speech_to_text.py --ollama-model llama3.2 --start-ollama --pull-ollama-model
```

## Install as a CLI Tool

This repository includes `pyproject.toml`, so you can install it in editable mode and run it as a command.

```bash
pip install -e .
speech2text-ollama --ollama-model llama3.2 --start-ollama
```

If your environment has restricted internet access during build isolation, use:

```bash
pip install -e . --no-build-isolation
```

## Common Commands

List audio devices:

```bash
python speech_to_text.py --list-devices
```

Use a specific microphone:

```bash
python speech_to_text.py --device 1
```

Tune speech-end detection:

```bash
python speech_to_text.py --silence-seconds 1.4 --vad-rms-threshold 0.008
```

Use a smaller Whisper model for faster startup:

```bash
python speech_to_text.py --model tiny.en
```

## How It Works

- Audio is captured in short blocks from the microphone.
- RMS energy is used to detect speech vs silence.
- An utterance is finalized when silence exceeds `--silence-seconds` or `--max-phrase-seconds` is reached.
- Whisper transcribes finalized utterances.
- If Ollama is enabled, each transcription is sent to `/api/generate` with streaming enabled.

## Requirements

- Python 3.10+
- A working microphone
- Internet access on first Whisper model download
- Ollama installed only if you use Ollama mode

## Troubleshooting

If first run hangs at model loading:

- Whisper is likely downloading model weights.
- Let it finish once.
- Or choose a smaller model: `--model tiny.en`.

If Ollama model is not detected:

- Run `ollama list` and check your model tag.
- Use `--ollama-model <name>`.
- Use `--pull-ollama-model` to auto-download.

If mic is cutting off early:

- Increase `--silence-seconds`.
- Lower `--vad-rms-threshold` for quieter speech.

## License

MIT. See `LICENSE`.
