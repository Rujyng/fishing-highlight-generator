from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from ..config import JSON_RESULTS_DIR, LOCAL_HIGHLIGHTS_DIR
from ..schema import INTERESTING_EVENTS
from ..settings import CatchSettings, TrimSettings
from ..video import get_video_duration
from .speech import align_stories


def load_interesting_windows_from_result(data, min_score):
    windows = []
    for item in data.get("candidate_highlights", []):
        if item.get("event_type") in INTERESTING_EVENTS and item.get("score", 0) >= min_score:
            windows.append(
                {
                    "start": float(item["start_sec"]),
                    "end": float(item["end_sec"]),
                    "score": item.get("score", 0),
                    "event_type": item.get("event_type"),
                }
            )
    return sorted(windows, key=lambda item: item["start"])


def load_interesting_windows(json_path, min_score):
    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return load_interesting_windows_from_result(data, min_score)


def resolve_json_path(json_arg):
    json_path = Path(json_arg)
    if json_path.exists():
        return json_path

    fallback = JSON_RESULTS_DIR / json_path.name
    if fallback.exists():
        return fallback

    return json_path


def merge_windows(windows, video_duration, pad=10, merge_gap=80, max_duration=90):
    if not windows:
        return []

    padded = []
    for window in windows:
        start = max(0, window["start"] - pad)
        end = min(video_duration, window["end"] + pad)

        padded.append(
            {
                "start": start,
                "end": end,
                "duration": end - start,
                "score": window["score"],
                "event_types": {window["event_type"]},
            }
        )

    padded.sort(key=lambda item: item["start"])

    no_overlap = []
    current = padded[0]

    for segment in padded[1:]:
        if segment["start"] <= current["end"]:
            current["end"] = max(current["end"], segment["end"])
            current["duration"] = current["end"] - current["start"]
            current["score"] += segment["score"]
            current["event_types"].update(segment["event_types"])
        else:
            no_overlap.append(current)
            current = segment

    no_overlap.append(current)

    clips = []
    current_segments = [no_overlap[0]]
    current_score = no_overlap[0]["score"]
    current_event_types = set(no_overlap[0]["event_types"])

    def total_duration(segments):
        return sum(segment["duration"] for segment in segments)

    def append_clip():
        clips.append(
            {
                "start": round(current_segments[0]["start"], 2),
                "end": round(current_segments[-1]["end"], 2),
                "segments": [
                    {
                        "start": round(segment["start"], 2),
                        "end": round(segment["end"], 2),
                        "duration": round(segment["duration"], 2),
                    }
                    for segment in current_segments
                ],
                "duration": round(total_duration(current_segments), 2),
                "score": current_score,
                "event_types": sorted(current_event_types),
            }
        )

    for segment in no_overlap[1:]:
        gap = segment["start"] - current_segments[-1]["end"]
        new_duration = total_duration(current_segments) + segment["duration"]

        if gap <= merge_gap and new_duration <= max_duration:
            current_segments.append(segment)
            current_score += segment["score"]
            current_event_types.update(segment["event_types"])
        else:
            append_clip()
            current_segments = [segment]
            current_score = segment["score"]
            current_event_types = set(segment["event_types"])

    append_clip()
    return clips


def build_catch_clip(bite, landed, end, video_duration, best_look=None, settings=None):
    """Build one clip that tells the story of a catch: bite, reeling, result.

    All times are seconds in the original video: when the rod is first pulled, when the
    fish is landed, and when the result is over. best_look is when the fish is first shown
    well after landing; if that is much later, the result jumps ahead to it. The bite and the
    result are always kept. A clip that is too long loses the middle of the reeling.
    """
    settings = settings or CatchSettings()
    if not 0 <= bite <= landed <= end or landed > video_duration:
        raise ValueError(
            f"Catch times must be in order and inside the video: "
            f"bite={bite}, landed={landed}, end={end}, video_duration={video_duration}"
        )
    if best_look is not None and not landed <= best_look < min(end, video_duration):
        raise ValueError(f"best_look={best_look} must be between landed={landed} and end={end}")
    if settings.landing_seconds >= settings.result_seconds:
        raise ValueError("landing_seconds must be shorter than result_seconds")
    if settings.lead_in + settings.result_seconds >= settings.max_duration:
        raise ValueError("max_duration must leave room for reeling after lead_in and result_seconds")

    start = max(0, bite - settings.lead_in)
    last_moment = min(end, video_duration)
    landing_end = landed + settings.landing_seconds

    if best_look is not None and best_look - landing_end >= settings.min_cut:
        look_end = best_look + settings.result_seconds - settings.landing_seconds
        spans = [(start, landing_end), (best_look, min(look_end, last_moment))]
    else:
        spans = [(start, min(landed + settings.result_seconds, last_moment))]

    excess = sum(span_end - span_start for span_start, span_end in spans) - settings.max_duration
    if excess > 0:
        final_start, final_end = spans[-1]
        final_result = final_end - max(final_start, landed)
        if excess < settings.min_cut and final_result >= 2 * settings.min_cut:
            # Barely too long: end a moment earlier instead of making a tiny jump in the reeling
            spans[-1] = (final_start, final_end - excess)
        else:
            middle = (bite + landed) / 2
            spans[:1] = [(start, middle - excess / 2), (middle + excess / 2, spans[0][1])]

    segments = [
        {
            "start": round(span_start, 2),
            "end": round(span_end, 2),
            "duration": round(span_end - span_start, 2),
        }
        for span_start, span_end in spans
    ]
    return {
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
        "segments": segments,
        "duration": round(sum(segment["duration"] for segment in segments), 2),
        "event_types": ["full_catch"],
    }


def build_catch_clips(catches, video_duration, max_duration):
    settings = CatchSettings(max_duration=max_duration)
    clips = []
    for catch in catches:
        bite, landed, end = catch["bite"], catch["landed"], catch["end"]
        if bite is None:
            bite = landed  # nothing to show before the landing
        if landed is None:
            # The fish got away: that moment takes the place of the landing
            landed, end = end, end + settings.lost_seconds
        clips.append(
            {
                **build_catch_clip(bite, landed, end, video_duration, catch["best_look"], settings),
                "event_types": [catch["type"]],
                "summary": catch["summary"],
                "interest": catch.get("interest", 0),
            }
        )
    return clips


def rank_clips(clips):
    """Put full catches first, then other catches, then stories, each from most to least interesting."""

    def order(clip):
        kind = clip["event_types"][0]
        group = {"full_catch": 0, "partial_catch": 1, "lost_fish": 1}.get(kind, 2)
        return group, -clip["interest"], clip["start"]

    return [{"rank": rank, **clip} for rank, clip in enumerate(sorted(clips, key=order), start=1)]


def build_story_clips(stories):
    clips = []
    for story in stories:
        segment = {
            "start": story["start"],
            "end": story["end"],
            "duration": round(story["end"] - story["start"], 2),
        }
        clips.append(
            {
                **segment,
                "segments": [segment],
                "event_types": [story["type"]],
                "summary": story["title"],
                "quote": story["quote"],
                "interest": story["interest"],
            }
        )
    return clips


def trim_video(video_path, output_path, segments):
    temp_files = []

    for index, segment in enumerate(segments, start=1):
        temp_path = output_path.parent / f"temp_segment_{index:02d}.mp4"
        temp_files.append(temp_path)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                str(segment["start"]),
                "-i",
                str(video_path),
                "-t",
                str(segment["duration"]),
                # Re-encode: copying can only start on a keyframe, up to seconds too early
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                str(temp_path),
            ],
            check=True,
        )

    concat_file = output_path.parent / "concat_list.txt"

    with open(concat_file, "w", encoding="utf-8") as file:
        for temp_file in temp_files:
            file.write(f"file '{temp_file.name}'\n")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file.name),
            "-c",
            "copy",
            str(output_path.name),
        ],
        cwd=output_path.parent,
        check=True,
    )

    for temp_file in temp_files:
        temp_file.unlink()

    concat_file.unlink()


def create_highlights_from_result(video_path, result, output_dir=None, settings=None):
    settings = settings or TrimSettings()
    video_path = Path(video_path)
    output_dir = Path(output_dir) if output_dir else LOCAL_HIGHLIGHTS_DIR / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    video_duration = get_video_duration(video_path)
    if "catches" in result:
        clips = build_catch_clips(result["catches"], video_duration, settings.max_duration)
        clips += build_story_clips(align_stories(video_path, result.get("stories", []), video_duration))
        clips = rank_clips(clips)
    else:
        clips = merge_windows(
            load_interesting_windows_from_result(result, settings.min_score),
            video_duration=video_duration,
            pad=settings.pad,
            merge_gap=settings.merge_gap,
            max_duration=settings.max_duration,
        )

    if not clips:
        print("No highlights found.")
        return {"clips": [], "output_dir": str(output_dir)}

    for index, clip in enumerate(clips, start=1):
        event = "_and_".join(clip["event_types"])
        output_path = output_dir / (
            f"highlight_{index:02d}_"
            f"{event}_"
            f"{int(clip['start'])}s_to_{int(clip['end'])}s.mp4"
        )

        print(f"Creating {output_path}")
        trim_video(video_path, output_path, segments=clip["segments"])
        clip["output_file"] = str(output_path)

    summary = {"clips": clips, "output_dir": str(output_dir)}
    summary_path = output_dir / "highlight_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump({"clips": clips}, file, indent=2)

    print(f"\nCreated {len(clips)} clip(s).")
    print(f"Saved to: {output_dir}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--min-score", type=float, default=60)
    parser.add_argument("--pad", type=float, default=10)
    parser.add_argument("--merge-gap", type=float, default=60)
    parser.add_argument("--max-duration", type=float, default=90)

    args = parser.parse_args(argv)

    json_path = resolve_json_path(args.json)
    video_path = Path(args.video)
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    with open(json_path, "r", encoding="utf-8") as file:
        result = json.load(file)

    create_highlights_from_result(
        video_path=video_path,
        result=result,
        settings=TrimSettings(
            min_score=args.min_score,
            pad=args.pad,
            merge_gap=args.merge_gap,
            max_duration=args.max_duration,
        ),
    )
