# Local voice recorder backend

This API accepts an audio file from a recorder, saves the original locally, transcribes it with Whisper, and writes a timestamped transcript to `.json` and `.txt` files. It also serves saved audio for playback and lets clients rename detected speakers.

The same server includes a small browser interface at `http://127.0.0.1:8000/` for recording, playback, transcript downloads, and speaker renaming. Open it from the same machine as the backend.

After transcription, use **Generate meeting notes** to ask Gemini for a summary, discussion points, decisions, action items and owners, and unresolved questions. The notes are saved as `.summary.json` and `.summary.md` alongside the recording.

## Run

Python 3.10–3.12 and FFmpeg must be installed. From this directory:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

The first run downloads the Whisper `base` model. Set `WHISPER_MODEL` to `tiny`, `small`, `medium`, or another Whisper model name to choose a different model. Set `RECORDINGS_DIR` to change the local output folder (default: `backend/recordings`).

Speaker diarization uses pyannote and needs a Hugging Face access token with access to the pyannote model. Set `HF_TOKEN` before starting the server. Without it, transcription still runs and segments use a default `Speaker 1` label.

## Gemini meeting notes

Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/api-keys), then set it in the same terminal before starting the server:

```sh
export GEMINI_API_KEY="your-key"
```

The default model is `gemini-4-hydrogen`; choose another available model with `GEMINI_MODEL`. Google currently lists Gemini Hydrogen input and output as free of charge on its free API tier, subject to account eligibility and rate limits. Google says free-tier content may be used to improve its products, so only send transcripts you are comfortable sharing with that service. [Pricing details](https://ai.google.dev/gemini-api/docs/pricing).

## API

- `POST /recordings` — multipart upload with the field name `audio`; saves audio and produces transcript files.
- `GET /recordings/{id}/audio` — returns the original recording for playback.
- `PATCH /recordings/{id}/speakers` — JSON body such as `{"speaker_id":"SPEAKER_00","name":"Alex"}`; updates both transcript files.
- `POST /recordings/{id}/analysis` — generates meeting notes from the saved transcript using Gemini.
- `GET /recordings/{id}/analysis/{json|md}` — downloads generated meeting notes.
- `GET /docs` — interactive API documentation.

Example upload:

```sh
curl -F 'audio=@meeting.webm' http://127.0.0.1:8000/recordings
```

The audio must be recorded by the client and uploaded when recording stops; this backend does not access the machine microphone directly. All files remain in the configured local output folder.
