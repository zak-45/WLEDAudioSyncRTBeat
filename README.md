# Aurora Beat Detector

Detects the tempo of the music this machine plays and sends it to Aurora Core as the real-time beat generator.
It records the output of a PipeWire sink (not a microphone), tracks the beats with the online RNN beat tracker of
[madmom](https://github.com/CPJKU/madmom), and posts the BPM of the last 6 beats to `/api/beat-generator/real-time`.
After 3 seconds of silence it stops the generator again.
Every BPM change and silence is logged, also when no core is configured or reachable.

## Prerequisites
- Linux with PipeWire (`pw-record` must be on the `PATH`).
- Python 3.11 or newer and a C compiler (madmom is installed from source).
- An integration user in Aurora Core with access to `setRealTimeBeatDetector` and `stopRealTimeBeatDetector`,
  and an API key for it.

madmom's code is BSD licensed, but its trained models are licensed CC BY-NC-SA 4.0 (non-commercial use only).

## Configuration
Copy `.env.example` to `.env` and fill it in:

| Variable     | Default        | Description                                                      |
|--------------|----------------|------------------------------------------------------------------|
| `URL`        |                | Root URL of Aurora Core, for example `http://localhost:3000`. Empty: only log |
| `API_KEY`    |                | API key of the integration user, required when `URL` is set      |
| `LOG_LEVEL`  | `INFO`         | `DEBUG` logs every detected beat with its level                  |
| `SILENCE_DB` | `-50`          | Level (dB) below which the audio counts as silence               |
| `AUDIO_SINK` | default sink   | Name or serial of the sink to record (see `pw-cli ls Node`)      |

## Running
```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

Run it as the user that owns the PipeWire session, for example as a systemd user service. If nobody logs in on the
machine, enable lingering for that user so the service starts at boot.
