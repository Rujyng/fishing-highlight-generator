# Fishing Highlight Generator

Python pipeline for turning fishing trip videos into downloadable highlight clips.

The product direction is intentionally simple: visitors choose a sample video or upload
their own video, choose whether captions should be included, and receive a set of
highlight clips to download. The analysis backend is an internal configuration choice,
not an end-user product control.

## Local Workflow

Analyze a video with the default backend:

```bash
PYTHONPATH=src python -m fishing_highlights --video vids/live_fishing.mp4
```

Run a specific internal analyzer:

```bash
PYTHONPATH=src python -m fishing_highlights --analyzer gemini --video vids/live_fishing.mp4
PYTHONPATH=src python -m fishing_highlights --analyzer twelvelabs --video vids/live_fishing.mp4
PYTHONPATH=src python -m fishing_highlights --analyzer rekognition --video vids/live_fishing.mp4 --bucket your-s3-bucket
```

Create highlights after analysis:

```bash
PYTHONPATH=src python -m fishing_highlights --video vids/live_fishing.mp4 --create-highlights
```

Create highlights with captions:

```bash
PYTHONPATH=src python -m fishing_highlights --video vids/live_fishing.mp4 --include-captions
```

Captions need an FFmpeg with the `subtitles` filter, such as Homebrew's `ffmpeg-full`. If several
are installed, the first one on your `PATH` that has it is used.

Captions use the language Whisper hears across all the clips of a video. Lines it isn't confident about
are left out, so noisy stretches can have no captions.

Set `FISHING_HIGHLIGHTS_ANALYZER` to change the default backend. Rekognition runs upload the video to
your S3 bucket and delete it afterwards, which needs the `s3:DeleteObject` permission.

After installing the package in editable mode, you can use the cleaner console command:

```bash
python -m pip install -e .
fishing-highlights --video vids/live_fishing.mp4
```

## What counts as a highlight

With the default Gemini analyzer, each run looks for:

- **Full catches:** the bite, the reeling and the result in one clip of up to 90 seconds. Long
  reeling is cut in the middle, and the result can jump ahead to the best look at the fish and
  to its release.
- **Fish that got away:** from the bite to a few seconds after the fish is lost.
- **Landings:** shown on their own when the bite can't be found.
- **Stories, thoughts, tips and facts:** up to three moments when the angler says something that
  makes sense on its own. Whisper lines these clips up with whole sentences.

Gemini watches the video in overlapping four-minute parts. Then it watches each catch again on its own,
which weeds out moments such as dolphins swimming past. If it saw a fish landed but not the bite, it
looks back through the earlier parts for the bite, so long fights stay in one clip.

Full catches are numbered first, then other catches, then stories, each from most to least
interesting. The Rekognition and TwelveLabs analyzers find moments when a fish is visible instead,
best first, and keep the best 90 seconds when the fish stays in view for longer.

Each run saves its clips in `highlights/<video name>/` and replaces the ones the last run made there.
Other files in that folder are left alone.

## Repository Layout

```text
src/fishing_highlights/
  analyzers/       Provider-specific analysis backends.
  pipeline/        Analysis, trimming, captioning, and local job orchestration.
  cli.py           Main command-line entry point.
  config.py        Product and local-development defaults.
  schema.py        Shared result contract helpers.
  settings.py      Dataclasses for pipeline configuration.
  video.py         Shared video utilities.

tests/             Standard-library unit tests for core behavior.
json_results/      Local generated analyzer output, ignored by git.
highlights/        Local generated highlight videos, ignored by git.
secrets/           Local key files, ignored by git.
vids/              Local input videos, ignored by git.
```

## Secrets

For local development, the scripts can read:

- `secrets/geminiAPI.key`
- `secrets/twelvelabsAPI.key`

For hosted production, use a managed secret store instead of files.
