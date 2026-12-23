from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from ..schema import build_analysis_result
from ..secrets import load_secret
from ..settings import AnalysisSettings
from ..video import build_windows, get_video_duration


# Two scans see the same catch at slightly different times
SAME_CATCH_SECONDS = 5

# A "bite" this close to the start of a later scan is usually a fish that was already hooked.
# The scan before it saw the real bite.
SCAN_EDGE_SECONDS = 5

# A fish "landed" this soon after another one, with no new bite, is the same fish shown again
SHOWN_AGAIN_SECONDS = 60
DEFAULT_INTEREST = 50

# Looking for a missed bite goes back from the landing in short parts, for up to 13 minutes.
# In longer parts, Gemini often said the fish was already hooked when it wasn't.
LOOK_BACK_SECONDS = 90
LOOK_BACK_OVERLAP_SECONDS = 10
MAX_LOOK_BACKS = 10
BITE_TRIES = 3

# Shown to Gemini around a catch when checking that it is real
CHECK_BEFORE_SECONDS = 10
CHECK_AFTER_SECONDS = 5

REQUEST_TIMEOUT_SECONDS = 180  # without a limit, a dropped connection can hang forever
MAX_BACKOFF_SECONDS = 60
MAX_WAIT_SECONDS = 120  # being told to wait longer usually means a daily limit has run out

MIN_STORY_SECONDS = 8
MAX_STORY_SECONDS = 60
MIN_STORY_INTEREST = 60
MAX_STORIES = 3

CATCH_PROMPT = """
Watch and listen to this fishing video and list every catch: a fish that takes the bait and gets
hooked, whether or not it is landed.

For each catch, give these moments as MM:SS.s from the start of this video:
- bite: the first instant the rod is pulled or the angler jerks it to set the hook. The angler
  often shouts something like "fish on!" right after, so the bite is just before those words.
  Small nibbles or hits that don't hook the fish are not the bite. Use null if the fish was
  already hooked when this video starts.
- landed: the first moment the fish is in the net or in the angler's hand. Use null if it gets away.
- best_look: the start of the clearest view of the fish held in the angler's hand, out of the net and
  close to the camera, that lasts a few seconds. This is often after the hook comes out, long after
  landing. Avoid moments when an arm or tool blocks the fish. Only if the angler never holds the
  fish, use its clearest view in the net. Use null if it is never clearly shown.
- end: when the fish is released, put away or lost, or the video ends.

Also give:
- summary: one short sentence about the catch, naming the kind of fish if you can tell.
- bite_evidence: what you saw and heard at the bite.

Rules:
- One fish is one catch: hooking, netting, unhooking, holding up and releasing the same fish all belong
  to it. A new catch needs a new bite, after the line has been cast again.
- Talking about fish, casting, baiting a hook or reeling in an empty line is not a catch.
- Only report what you can see or hear. If there is no catch, return an empty list.
"""

_TIME = {"type": ["string", "null"], "description": "MM:SS.s from the start of this video"}

CATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "catches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "bite_evidence": {"type": "string"},
                    "bite": _TIME,
                    "landed": _TIME,
                    "best_look": _TIME,
                    "end": _TIME,
                    "summary": {"type": "string"},
                },
                "required": ["bite_evidence", "bite", "landed", "best_look", "end", "summary"],
            },
        }
    },
    "required": ["catches"],
}


# Scans often miss the bite of a long fight, but asking about one short part finds it
BITE_PROMPT = """
Watch and listen to this short part of a fishing video.

- at_start: what the angler is doing in the first three seconds. "fighting a fish" means holding a rod
  that is bent under the weight of a fish, or reeling one in. Everything else is "something else", such as
  driving, casting, waiting, talking, or rods standing in their holders.
- bite_evidence: what you see and hear at the moment a fish gets hooked in this part.
- bite: MM:SS.s from the start of this video, the first instant the rod is pulled or the angler jerks it to
  set the hook. The angler often shouts something like "fish on!" right after, so the bite is just before
  those words. Small nibbles, and rods that sway in their holders while the boat moves, are not the bite.
  Use null if the angler was already fighting the fish when this video starts, or if no fish is hooked.
"""

BITE_SCHEMA = {
    "type": "object",
    "properties": {
        "at_start": {"type": "string", "enum": ["fighting a fish", "something else"]},
        "bite_evidence": {"type": "string"},
        "bite": _TIME,
    },
    "required": ["at_start", "bite_evidence", "bite"],
}

# Doesn't mention what the scan reported, because Gemini tends to agree with what it is told
CHECK_PROMPT = """
Watch this short part of a fishing video and say what really happens in it. Don't assume that a fish is caught.

- what_happens: one or two sentences on what you see, in order.
- hooked: true only if you see a fish pulling on the main angler's own line, with the rod bent or shaking
  under its weight. The main angler is the person filming, or the one the video follows.
- who_lands_it: who brings a fish out of the water into their own net, hands or boat. "main angler",
  "someone else" if it is another person nearby, such as a friend in another boat, or "nobody".

Go only by what you see happen in this part. A fish that is already out of the water when the part starts
was caught earlier: holding, unhooking or releasing it doesn't count as hooking or landing it, and neither
does talking about it.

These are not catches: animals swimming or jumping freely, underwater views of animals that are not on a
line, crab pots and nets, and a rod that is only bouncing in its holder.
"""

CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "what_happens": {"type": "string"},
        "hooked": {"type": "boolean"},
        "who_lands_it": {"type": "string", "enum": ["main angler", "someone else", "nobody"]},
    },
    "required": ["what_happens", "hooked", "who_lands_it"],
}

# Asked on its own: asking for a score while finding catches made Gemini list the same fish twice
RATING_PROMPT = """
These catches happen in this fishing video:
{catches}

Rate how exciting each one is to watch, from 0 to 100, in the same order. Consider the fight, the size
or kind of fish, and the angler's reaction. 50 is an ordinary catch. Above 80 is something people would
send to a friend.
"""

RATING_SCHEMA = {
    "type": "object",
    "properties": {"ratings": {"type": "array", "items": {"type": "integer"}}},
    "required": ["ratings"],
}

STORY_PROMPT = """
Listen to this fishing video and find moments when the angler says something worth sharing as a
short clip on its own: a story, a personal thought or feeling about fishing, a useful tip, or an
interesting fact.

A viewer who sees only the clip, with no idea what came before, must understand it and find it
interesting. These are never enough by themselves:
- greeting viewers, reading out names, thanking people for gifts or likes
- reading a viewer's message aloud, even if the message tells a story
- asking for likes, follows or subscribes
- describing what is happening right now, such as casting, waiting, bites, or a fish on the line
- short remarks like "nice fish" or "that was a good one"

For each moment, give:
- start: MM:SS.s from the start of this video, just before the first word of the sentence that
  opens the thought.
- end: MM:SS.s, just after the last word of the sentence that finishes it. Leave out greetings and
  thank-yous before and after. Include every sentence that belongs to the thought. The whole moment
  should last 10 to 60 seconds.
- opening: the first sentence of the moment, word for word.
- closing: the last sentence of the moment, word for word.
- kind: "story", "thought", "tip" or "fact".
- title: at most 8 words saying what it is about.
- quote: its most interesting sentence, word for word.
- interest: 0 to 100, how much someone who doesn't follow this angler would enjoy the clip.
  50 is mildly interesting. Above 80 is something they would send to a friend.

Most videos have only a few such moments, and many have none. If there are none, return an empty
list. Do not make up words that are not said.
"""

_STORY_TIME = {"type": "string", "description": "MM:SS.s from the start of this video"}

STORY_SCHEMA = {
    "type": "object",
    "properties": {
        "stories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quote": {"type": "string"},
                    "opening": {"type": "string"},
                    "closing": {"type": "string"},
                    "start": _STORY_TIME,
                    "end": _STORY_TIME,
                    "kind": {"type": "string", "enum": ["story", "thought", "tip", "fact"]},
                    "title": {"type": "string"},
                    "interest": {"type": "integer"},
                },
                "required": [
                    "quote", "opening", "closing", "start", "end", "kind", "title", "interest"
                ],
            },
        }
    },
    "required": ["stories"],
}


class GeminiFileProcessingError(RuntimeError):
    pass


class GeminiReplyError(RuntimeError):
    """Gemini answered, but the reply was empty or cut off."""


def cut_clip(video_path: Path, out_path: Path, start: float, duration: float) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            str(start),
            "-i",
            str(video_path),
            "-t",
            str(duration),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            # Gemini looks at 1 frame per second, so a low frame rate loses nothing and is quicker
            "-r",
            "10",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "26",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            str(out_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def wait_for_file(client, uploaded_file, timeout_seconds=120, poll_seconds=2):
    started_at = time.monotonic()

    while True:
        state = getattr(uploaded_file, "state", None)
        state_name = str(getattr(state, "name", state or "")).upper()

        if state_name == "ACTIVE":
            return uploaded_file

        if state_name == "FAILED":
            file_name = getattr(uploaded_file, "name", "unknown")
            raise GeminiFileProcessingError(
                f"Gemini file processing failed for {file_name} with state={state_name}"
            )

        if time.monotonic() - started_at > timeout_seconds:
            file_name = getattr(uploaded_file, "name", "unknown")
            raise TimeoutError(
                f"Timed out waiting for Gemini file {file_name} to become ACTIVE; last state={state_name}"
            )

        time.sleep(poll_seconds)
        uploaded_file = client.files.get(name=uploaded_file.name)


def parse_json(text: str | None):
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
        text = text.rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise GeminiReplyError(f"Gemini sent an unreadable reply: {text[:100]!r}") from error


def is_retryable_error(error):
    if isinstance(error, GeminiReplyError):
        return True

    text = str(error).lower()
    retryable_markers = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "resource_exhausted",
        "unavailable",
        "internal",
        "deadline",
        "timeout",
        "timed out",
        "temporarily",
        "high demand",
        "file processing failed",
    )
    return any(marker in text for marker in retryable_markers)


def parse_time(value):
    """Turn "MM:SS.s" (or "H:MM:SS") into seconds. Returns None if there is no usable time."""
    if value is None or not re.fullmatch(r"(\d+:){1,2}\d{1,2}(\.\d+)?", str(value).strip()):
        return None
    seconds = 0.0
    for part in str(value).strip().split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def catch_type(bite, landed):
    if landed is None:
        return "lost_fish"
    return "partial_catch" if bite is None else "full_catch"  # partial: the bite wasn't seen


def read_catches(data, offset, duration):
    """Turn one reply into catches timed from the start of the original video.

    Moments that are missing or out of order become None, so later steps can trust the rest.
    """
    catches = []
    for item in data.get("catches", []):
        times = {name: parse_time(item.get(name)) for name in ("bite", "landed", "best_look", "end")}
        times = {
            name: value if value is not None and value < duration else None
            for name, value in times.items()
        }
        bite, landed, best_look, end = times.values()
        if bite is not None and offset > 0 and bite < SCAN_EDGE_SECONDS:
            bite = None

        if landed is not None and bite is not None and landed < bite:
            landed = None
        begin = bite if bite is not None else landed
        if begin is None:
            continue
        latest = landed if landed is not None else begin
        if end is None or end <= latest:
            end = duration
        if landed is None or best_look is None or not landed <= best_look < end:
            best_look = None

        catches.append(
            {
                "type": catch_type(bite, landed),
                **{
                    name: None if value is None else round(offset + value, 2)
                    for name, value in (
                        ("bite", bite), ("landed", landed), ("best_look", best_look), ("end", end)
                    )
                },
                "summary": str(item.get("summary", "")).strip(),
                "bite_evidence": str(item.get("bite_evidence", "")).strip(),
            }
        )
    return join_repeats(catches)


def join_repeats(catches):
    joined = []
    for catch in sorted(catches, key=catch_begin):
        last = joined[-1] if joined else None
        if (
            last
            and last["landed"] is not None
            and catch["bite"] is None
            and catch["landed"] - last["end"] <= SHOWN_AGAIN_SECONDS
        ):
            # The later look is usually the better one: the fish is out of the net by then
            if catch["best_look"] is not None and catch["best_look"] >= last["landed"]:
                last["best_look"] = catch["best_look"]
            last["end"] = max(last["end"], catch["end"])
        else:
            joined.append(catch)
    return joined


def read_stories(data, offset, duration):
    """Turn one reply into stories timed from the start of the original video."""
    stories = []
    for item in data.get("stories", []):
        start, end = parse_time(item.get("start")), parse_time(item.get("end"))
        if start is None or end is None:
            continue
        end = min(end, duration)
        if not MIN_STORY_SECONDS <= end - start <= MAX_STORY_SECONDS:
            continue
        stories.append(
            {
                "type": item["kind"],
                "start": round(offset + start, 2),
                "end": round(offset + end, 2),
                "interest": int(item["interest"]),
                "title": str(item["title"]).strip(),
                "quote": str(item["quote"]).strip(),
                "opening": str(item["opening"]).strip(),
                "closing": str(item["closing"]).strip(),
            }
        )
    return stories


def pick_stories(stories, catches):
    """Keep the few best stories, once each, leaving out talk that is part of a catch."""

    def overlaps(story, start, end):
        return story["start"] < end and start < story["end"]

    picked = []
    # Overlapping scans hear the same story twice. Prefer the higher score, then the longer version.
    for story in sorted(stories, key=lambda s: (s["interest"], s["end"] - s["start"]), reverse=True):
        if (
            story["interest"] >= MIN_STORY_INTEREST
            and not any(overlaps(story, other["start"], other["end"]) for other in picked)
            and not any(overlaps(story, catch_begin(catch), catch["end"]) for catch in catches)
        ):
            picked.append(story)
    return picked[:MAX_STORIES]


def upload_clip(client, clip_path: Path):
    uploaded = client.files.upload(file=str(clip_path))
    try:
        return wait_for_file(client, uploaded)
    except Exception:
        delete_upload(client, uploaded)
        raise


def delete_upload(client, uploaded):
    try:
        client.files.delete(name=uploaded.name)
    except Exception as error:
        # Not worth losing the results over: Google deletes uploads by itself after 48 hours
        print(f"Could not delete {uploaded.name} from Gemini: {str(error)[:200]}")


def ask(client, uploaded, model_name: str, prompt: str, schema: dict):
    from google.genai import types

    # Gemini's default of 1 frame per second worked best here. At 4 it invented extra catches.
    response = client.models.generate_content(
        model=model_name,
        contents=[uploaded, prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=schema,
        ),
    )
    return parse_json(response.text)


def call_with_retries(call, retries, sleep_seconds):
    for attempt in range(1, retries + 1):
        try:
            return call()
        except Exception as error:
            if attempt >= retries or not is_retryable_error(error):
                raise

            # Busy spells often last a while
            wait_seconds = min(sleep_seconds * 4**attempt, MAX_BACKOFF_SECONDS)
            suggested = re.search(r"retry in ([\d.]+)s", str(error))
            if suggested:
                wait_seconds = max(wait_seconds, float(suggested[1]) + 1)
            if wait_seconds > MAX_WAIT_SECONDS:
                raise
            print(f"Temporary Gemini error on attempt {attempt}/{retries}: {str(error)[:200]}")
            print(f"Retrying in {wait_seconds:.0f} seconds...")
            time.sleep(wait_seconds)


def rate_catches(ask_gemini, catches, offset):
    """Add an interest score to the catches found in one scan."""
    if not catches:
        return []

    def clock(seconds):
        minutes, seconds = divmod(round(seconds - offset), 60)
        return f"{minutes:02d}:{seconds:02d}"

    listed = "\n".join(
        f"{number}. {clock(catch_begin(catch))} to {clock(catch['end'])}: {catch['summary']}"
        for number, catch in enumerate(catches, start=1)
    )
    ratings = ask_gemini(RATING_PROMPT.format(catches=listed), RATING_SCHEMA)["ratings"]
    if len(ratings) != len(catches):
        ratings = [DEFAULT_INTEREST] * len(catches)
    return [{**catch, "interest": int(rating)} for catch, rating in zip(catches, ratings)]


def catch_begin(catch):
    return catch["landed"] if catch["bite"] is None else catch["bite"]


def is_same_catch(first, second):
    """Whether two scans saw the same fish. There is one angler, so fights never overlap."""
    for earlier, later in ((first, second), (second, first)):
        if (
            earlier["landed"] is not None
            and later["bite"] is not None
            and later["bite"] > earlier["landed"] + SAME_CATCH_SECONDS
        ):
            return False  # a bite after a landing is the next fish

    def span(catch, last):
        begin = catch_begin(catch)
        return begin, begin if catch[last] is None else catch[last]

    # A scan that starts mid-catch misses the bite, so compare it with the whole catch instead
    last = "end" if first["bite"] is None or second["bite"] is None else "landed"
    (first_begin, first_end), (second_begin, second_end) = span(first, last), span(second, last)
    return (
        first_begin <= second_end + SAME_CATCH_SECONDS
        and second_begin <= first_end + SAME_CATCH_SECONDS
    )


def join_halves(first, second):
    """Join a bite seen by one scan with the landing seen by the next. Returns None if they aren't that."""
    for with_bite, with_landing in ((first, second), (second, first)):
        if (
            with_bite["landed"] is None
            and with_landing["bite"] is None
            and with_bite["bite"] <= with_landing["landed"]
        ):
            return {
                **with_landing,
                "type": "full_catch",
                "bite": with_bite["bite"],
                "bite_evidence": with_bite["bite_evidence"],
                "interest": max(first["interest"], second["interest"]),
            }
    return None


def merge_scans(scans):
    """Combine the catches from overlapping scans, given as (scan_end, catches) pairs."""

    def quality(found):
        scan_end, catch = found
        # Prefer the scan that saw the whole catch, then the one that saw the most after the bite
        return catch["type"] == "full_catch", scan_end - catch_begin(catch)

    found = [(scan_end, catch) for scan_end, catches in scans for catch in catches]
    kept = []
    for scan_end, catch in sorted(found, key=quality, reverse=True):
        same = next((i for i, other in enumerate(kept) if is_same_catch(catch, other)), None)
        if same is None:
            kept.append(catch)
            continue
        joined = join_halves(kept[same], catch) or kept[same]
        saw_the_end = catch["landed"] is not None and catch["end"] < scan_end
        if joined["landed"] is not None and saw_the_end:
            # The scan that saw the bite may have stopped before the fish was released
            joined = {**joined, "end": max(joined["end"], catch["end"])}
        kept[same] = joined
    return sorted(kept, key=catch_begin)


def find_bite(open_part, landed, earliest):
    """Look back from a landing, one part at a time. Returns the bite and its evidence, or None."""
    end = landed
    for _ in range(MAX_LOOK_BACKS):
        start = max(earliest, end - LOOK_BACK_SECONDS)
        length = end - start
        if length < SCAN_EDGE_SECONDS:
            break
        with open_part(start, end) as ask_gemini:
            answers = [ask_gemini(BITE_PROMPT, BITE_SCHEMA)]
            if answers[0]["at_start"] == "fighting a fish":
                if start == earliest:
                    break
                end = start + LOOK_BACK_OVERLAP_SECONDS
                continue
            answers += [ask_gemini(BITE_PROMPT, BITE_SCHEMA) for _ in range(BITE_TRIES - 1)]
        bites = [
            (bite, str(answer["bite_evidence"]).strip())
            for answer in answers
            if (bite := parse_time(answer["bite"])) is not None and bite < length
        ]
        if not bites:
            break
        # Wrong answers are usually late: they give a later pull on the rod instead of the first
        bite, evidence = min(bites)
        return round(start + bite, 2), evidence
    return None


def add_missing_bites(catches, open_part):
    """Turn landings into full catches by finding the bites that the scans missed."""
    completed = []
    for catch in catches:
        if catch["bite"] is None:
            # The fight can't have started before the previous fish was landed
            landings = [c["landed"] for c in catches if c["landed"] is not None]
            earliest = max((time for time in landings if time < catch["landed"]), default=0)
            print(f"Looking for the bite before the landing at {catch['landed']:.0f}s")
            found = find_bite(open_part, catch["landed"], earliest)
            if found:
                bite, evidence = found
                catch = {**catch, "type": "full_catch", "bite": bite, "bite_evidence": evidence}
        completed.append(catch)
    # A scan may have seen the start of the same fight and taken it for a fish that got away
    return merge_scans([(0, completed)])


def is_real_catch(catch, open_part, duration):
    """Watch one catch again on its own. Scans sometimes report animals swimming past or a friend's fish."""
    start = max(0, catch_begin(catch) - CHECK_BEFORE_SECONDS)
    end = min(duration, catch["end"] + CHECK_AFTER_SECONDS)
    with open_part(start, end) as ask_gemini:
        seen = ask_gemini(CHECK_PROMPT, CHECK_SCHEMA)
    real = seen["hooked"] and (catch["landed"] is None or seen["who_lands_it"] == "main angler")
    if not real:
        print(f"Dropped at {start:.0f}s: {catch['summary']} Second look: {seen['what_happens']}")
    return real


def analyze_video(video_path: Path, settings: AnalysisSettings):
    from google import genai
    from google.genai import types

    api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or load_secret("geminiAPI.key")
    )
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY or add secrets/geminiAPI.key first")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
    )
    duration = get_video_duration(video_path)
    windows = build_windows(duration, settings.window_seconds, settings.stride_seconds)
    # Once a scan reaches the end of the video, later ones would only repeat part of it
    windows = [w for i, w in enumerate(windows) if i == 0 or windows[i - 1][1] < w[1]]
    if settings.max_windows:
        windows = windows[:settings.max_windows]

    def retry(call):
        # A scan that keeps failing stops the run, so a gap is never mistaken for "nothing here"
        return call_with_retries(call, settings.retries, settings.sleep_seconds)

    scans, stories = [], []
    with tempfile.TemporaryDirectory() as tmp:

        @contextmanager
        def open_part(start, end):
            """Upload one part of the video and give a function that asks Gemini about it."""
            clip_path = Path(tmp) / "part.mp4"
            cut_clip(video_path, clip_path, start, end - start)
            uploaded = retry(lambda: upload_clip(client, clip_path))
            try:
                yield lambda prompt, schema: retry(
                    lambda: ask(client, uploaded, settings.model_name, prompt, schema)
                )
            finally:
                delete_upload(client, uploaded)

        for start, end in windows:
            print(f"Looking for catches and stories in {start:.0f}s-{end:.0f}s")
            with open_part(start, end) as ask_gemini:
                # One question at a time: catches are found less reliably when more is asked at once
                catches = read_catches(ask_gemini(CATCH_PROMPT, CATCH_SCHEMA), start, end - start)
                scans.append((end, rate_catches(ask_gemini, catches, start)))
                stories += read_stories(ask_gemini(STORY_PROMPT, STORY_SCHEMA), start, end - start)

        catches = [c for c in merge_scans(scans) if is_real_catch(c, open_part, duration)]
        catches = add_missing_bites(catches, open_part)

    return build_analysis_result(
        video_path, [], [], catches=catches, stories=pick_stories(stories, catches)
    )
