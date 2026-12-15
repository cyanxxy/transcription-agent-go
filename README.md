<div align="center">

# Transcription Agent

**Turn recordings into speaker-labeled, timestamped transcripts with Gemini, Microsoft, Meta, or OpenRouter.**

[![CI](https://github.com/cyanxxy/transcription-agent-go/actions/workflows/ci.yml/badge.svg)](https://github.com/cyanxxy/transcription-agent-go/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/cyanxxy/transcription-agent-go)](https://github.com/cyanxxy/transcription-agent-go/releases/latest)
[![Go](https://img.shields.io/badge/Go-1.26%2B-00ADD8?logo=go&logoColor=white)](go.mod)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

[Quickstart](#quickstart) · [Models](#models) · [CLI](#cli) · [HTTP API](#http-api) · [Deploying](#deploying)

<img src="docs/ui.png" alt="Transcription Studio: transcript with speakers, a waveform colored by speaker, and details" width="960" />

</div>

## Features

| | |
|---|---|
| **Who said what, and when** | Speaker labels and timestamps on every line, with a waveform colored by speaker that you can click to play any moment. |
| **Word for word, or cleaned up** | Keep every word with speakers and timing, or get tidy text with fillers removed and lists, dates, and numbers formatted. |
| **Long recordings** | Audio is split at pauses, transcribed in parallel, and stitched back into one transcript. |
| **Export anywhere** | Word, Markdown, text, SRT, WebVTT, CSV, or JSON, with the speaker names you choose. |
| **Your choice of model** | Gemini Transcribe 1 by default, Microsoft or Meta speech models (directly or through OpenRouter), or a Gemini model whose transcript a review agent checks against the audio. |
| **Fast to use** | Search transcripts and commands with ⌘K (Ctrl+K); play, copy, and move between lines from the keyboard. Light and dark themes. |
| **Built to run** | A web app (Transcription Studio) and a single-binary CLI. Jobs survive restarts. Linux, macOS, Windows, and Docker. |

## Quickstart

You need **Go 1.26+**, **FFmpeg**, and an API key for one provider.

```bash
git clone https://github.com/cyanxxy/transcription-agent-go.git
cd transcription-agent-go
make build
./bin/transcription-server --addr 127.0.0.1:8080
```

Open **http://localhost:8080**, click **API keys**, add a key, and drop in a recording.

<details>
<summary><b>Windows</b></summary>

```powershell
winget install GoLang.Go
winget install Gyan.FFmpeg
git clone https://github.com/cyanxxy/transcription-agent-go.git
cd transcription-agent-go
go build -o bin\transcription-server.exe .\cmd\server
go build -o bin\transcriber-cli.exe .\cmd\cli
.\bin\transcription-server.exe --addr 127.0.0.1:8080
```

Open a new terminal after installing so `ffmpeg` is on `PATH`.
</details>

<details>
<summary><b>Docker</b></summary>

```bash
make docker
docker run --rm -p 8080:8080 -e GEMINI_API_KEY transcription-agent:dev
```

Mount a volume at `/app/data/jobs` to keep jobs across restarts.
</details>

## API keys

Add keys in the web app (**API keys**, from the server's own machine), with the CLI, or through the environment. Environment variables win.

| Provider | Environment | CLI |
|---|---|---|
| Gemini | `GEMINI_API_KEY` | `transcriber-cli auth set gemini` |
| Microsoft | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_ENDPOINT` | `transcriber-cli auth set microsoft` |
| Meta | `META_API_KEY` | `transcriber-cli auth set meta` |
| OpenRouter | `OPENROUTER_API_KEY` | `transcriber-cli auth set openrouter` |

Keys are stored on the server with owner-only permissions and never reach the browser.

## Models

**Transcribe once.** One pass by a speech model: fast, with speakers and timing.

| Model | Notes |
|---|---|
| `gemini-transcribe-1` | **Default.** Speakers and word timing, or cleaned-up text in [smart mode](#transcription-style) |
| `MAI-Transcribe-2.5` | Microsoft (preview); needs a Standard Speech resource in a [supported region](https://learn.microsoft.com/azure/ai-services/speech-service/regions). Limited to 100 hours of audio a day |
| `muse-voice-transcribe-1.0` | Meta; speaker turns |

**Through OpenRouter.** One [OpenRouter](https://openrouter.ai/docs/guides/overview/multimodal/stt) key instead of a key per provider. Only these three models are supported, named by their OpenRouter slugs.

| Model | Notes |
|---|---|
| `microsoft/mai-transcribe-2.5` | Speakers and word timing; can be checked by the review agent |
| `google/gemini-3.5-transcribe` | Text only: OpenRouter offers no timestamps or speakers for it |
| `meta/muse-voice-transcribe-1.0` | Text only, as above |

A text-only model gives plain text like [smart mode](#transcription-style): no speakers or timing, and no `srt` or `vtt` export.

**Review agent.** For hard audio: the model transcribes the recording, then a review agent checks the transcript. It can listen to parts of the audio again, ask another model for a second opinion on a section, correct lines, and flag what it could not resolve. It picks up [skills](.skills/) such as speaker labeling or multilingual audio when it needs them.

| Model | Notes |
|---|---|
| `gemini-4-hydrogen` | The standard choice |
| `gemini-3.5-flash-lite` | Lower cost |
| `gemini-4-neon` | Deeper reasoning than Hydrogen; slower and more expensive, with no free tier |
| `gemini-4-carbon` | The most capable and most expensive; no free tier |

- A speech model can also be checked by the review agent: **Double-check** in the web app, `--speech-review` in the CLI.
- Any of the four models can be the reviewer (`--judge-model`). Hydrogen and Neon take `low`, `medium`, `high`, or `xhigh` thinking; Carbon takes `low` to `high`; Flash-Lite takes `minimal` to `high`.
- A reviewed run never throws away finished work. A section that fails becomes a marked gap, and if the agent runs out of budget its changes so far are kept and the transcript is marked for your review. Runs are limited to two hours (`--max-run-time`) and one million tokens (`--agent-max-tokens`).
- Retired names still work: `gemini-3.5-transcribe` selects Gemini Transcribe 1, `gemini-3.8-flash` selects Hydrogen, and `MAI-Transcribe-2` selects MAI-Transcribe-2.5.

### Transcription style

Gemini Transcribe 1 has two modes: **Style** in the web app, `--mode` in the CLI, `transcription_mode` in the API.

| Mode | You get | Exports |
|---|---|---|
| `verbatim` (default) | Every word, with speakers and word timing | All formats |
| `smart` | Cleaned-up text: no fillers or false starts; lists, dates, and numbers formatted. No speakers or timing | `txt`, `md`, `docx`, `csv`, `json` |

Smart mode cannot be combined with the review agent.

## CLI

```bash
./bin/transcriber-cli auth set gemini

# Word-for-word transcript with named speakers and tricky terms
./bin/transcriber-cli interview.m4a -o interview.docx \
  --language-codes en-US --speakers "Alice,Bob" --terms "Kubernetes,Grafana"

# Cleaned-up text
./bin/transcriber-cli memo.m4a -o memo.md --mode smart
```

The format follows the `-o` extension: `.txt` `.md` `.docx` `.srt` `.vtt` `.csv` `.json`. Without `-o`, the transcript goes to stdout and progress to stderr.

- Options go before or after the audio file; one file per run.
- `--terms` and `--keywords` are sent to Gemini Transcribe 1, MAI-Transcribe-2.5, and the OpenRouter models as a vocabulary list.
- The input and output paths are checked before any audio is sent.
- Ctrl-C stops the run; press it again to quit at once. Exit codes: `1` failed, `2` bad usage, `130` interrupted.

Run `./bin/transcriber-cli -h` for every option.

## HTTP API

```bash
# Start a job
curl -F audio=@meeting.m4a -F model_name=gemini-transcribe-1 http://localhost:8080/api/jobs
# → {"job_id":"…"}

# Follow progress, then download
curl -N http://localhost:8080/api/jobs/<job_id>/stream
curl -OJ "http://localhost:8080/api/jobs/<job_id>/export?format=srt"
```

| Endpoint | |
|---|---|
| `POST /api/jobs` | Upload audio and start a job |
| `GET /api/jobs` | List retained jobs, newest first (localhost only) |
| `GET /api/jobs/{id}/stream` | Live progress (Server-Sent Events, resumable) |
| `GET /api/jobs/{id}/export` | Download as `txt`, `md`, `docx`, `srt`, `vtt`, `csv`, or `json` |
| `POST /api/jobs/{id}/cancel` · `/review` | Cancel, or accept/reject a flagged transcript |
| `GET /healthz` · `/readyz` | Health probes |

Form fields mirror the CLI: `language_codes`, `speakers`, `transcription_mode`, `speech_review`, `remove_fillers`, `chunk_strategy`, and more.

## Configuration

Most settings have sensible defaults. The ones you'll likely touch:

| Flag | Env | Default |
|---|---|---|
| `--addr` | `HTTP_ADDR` | `:8080` |
| `--auth-token` | `API_AUTH_TOKEN` | none; set it when exposed beyond localhost |
| `--job-dir` | `JOB_DIR` | `./data/jobs` |
| `--job-ttl` | `JOB_TTL` | `30m` |
| `--max-concurrency` | `MAX_CONCURRENCY` | `4` |
| `--max-upload-bytes` | `MAX_UPLOAD_BYTES` | 200 MiB |

Run `./bin/transcription-server -h` for the full list.

## Deploying

The server ships with retries, durable jobs, graceful shutdown, structured logs, and strict security headers. Before going live:

- Set `API_AUTH_TOKEN` or put it behind an authenticating proxy; jobs spend your provider quota.
- Terminate TLS at a reverse proxy, and wire `/healthz` and `/readyz` to your orchestrator.
- Keep `JOB_DIR` on a persistent volume; recordings and transcripts are sensitive.

## Development

```bash
make test-race   # tests with the race detector
make lint        # golangci-lint
make -B build    # rebuild after editing only web files
```

CI runs lint, vulnerability scanning, and the test suite on Linux and Windows, and builds the Docker image. Code lives in `cmd/` (server, CLI) and `internal/` (workflow, providers, audio, exports).

## License

[Apache 2.0](LICENSE)
