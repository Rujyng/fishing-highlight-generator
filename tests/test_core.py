import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fishing_highlights.config import apply_analyzer_defaults, default_output_path, normalize_analyzer
from fishing_highlights.cli import parse_args
from fishing_highlights.analyzers import gemini
from fishing_highlights.analyzers.gemini import (
    GeminiReplyError,
    add_missing_bites,
    call_with_retries,
    catch_type,
    find_bite,
    is_real_catch,
    is_retryable_error as is_retryable_gemini_error,
    merge_scans,
    parse_json,
    parse_time,
    pick_stories,
    rate_catches,
    read_catches,
    read_stories,
)
from fishing_highlights.analyzers import rekognition
from fishing_highlights.pipeline.captioning import burn_captions, caption_directory, find_caption_ffmpeg, write_srt
from fishing_highlights.pipeline.speech import find_story_edges, split_sentences
from fishing_highlights.pipeline.trimming import (
    build_catch_clip,
    build_catch_clips,
    build_story_clips,
    create_highlights_from_result,
    load_interesting_windows_from_result,
    merge_windows,
    rank_clips,
    trim_video,
)
from fishing_highlights.schema import rank_candidates
from fishing_highlights.settings import AnalysisSettings, CatchSettings, TrimSettings
from fishing_highlights.video import build_windows, get_video_duration


class CoreBehaviorTests(unittest.TestCase):
    def test_build_windows_supports_overlap(self):
        self.assertEqual(
            build_windows(video_duration=45, window_seconds=20, stride_seconds=10),
            [(0.0, 20.0), (10.0, 30.0), (20.0, 40.0), (30.0, 45), (40.0, 45)],
        )

    def test_short_final_window_is_skipped(self):
        self.assertEqual(
            build_windows(video_duration=43, window_seconds=20, stride_seconds=10),
            [(0.0, 20.0), (10.0, 30.0), (20.0, 40.0), (30.0, 43)],
        )

    def test_candidate_ranking_adds_rank_and_duration(self):
        candidates = [
            {"start_sec": 10, "end_sec": 20, "score": 80},
            {"start_sec": 30, "end_sec": 34, "score": 90},
        ]

        rank_candidates(candidates)

        self.assertEqual(candidates[0]["score"], 90)
        self.assertEqual(candidates[0]["rank"], 1)
        self.assertEqual(candidates[0]["duration"], 4)

    def test_trim_loader_accepts_shared_result_contract(self):
        result = {
            "candidate_highlights": [
                {
                    "start_sec": 1,
                    "end_sec": 6,
                    "score": 75,
                    "event_type": "fish_shown_on_camera",
                },
                {
                    "start_sec": 7,
                    "end_sec": 8,
                    "score": 99,
                    "event_type": "low_interest",
                },
            ]
        }

        windows = load_interesting_windows_from_result(result, min_score=60)

        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["start"], 1)

    def test_merge_windows_combines_overlapping_segments(self):
        clips = merge_windows(
            [
                {"start": 10, "end": 20, "score": 80, "event_type": "fish_shown_on_camera"},
                {"start": 18, "end": 25, "score": 90, "event_type": "fish_shown_on_camera"},
            ],
            video_duration=60,
            pad=0,
            merge_gap=10,
            max_duration=90,
        )

        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0]["start"], 10)
        self.assertEqual(clips[0]["end"], 25)

    def fish(self, *times_and_scores):
        return [
            {"start": start, "end": end, "score": score, "event_type": "fish_shown_on_camera"}
            for start, end, score in times_and_scores
        ]

    def test_long_run_of_fish_is_cut_to_the_part_with_the_best_moment(self):
        # Fish in view from 100s to 250s, at its best at 200s
        windows = self.fish(*[(start, start + 10, 95 if start == 200 else 80) for start in range(100, 250, 10)])

        [clip] = merge_windows(windows, video_duration=900, pad=10, merge_gap=60, max_duration=90)

        self.assertEqual(clip["duration"], 90)
        self.assertLessEqual(clip["start"], 200)
        self.assertGreaterEqual(clip["end"], 210)

    def test_one_window_longer_than_the_limit_is_cut(self):
        [clip] = merge_windows(self.fish((100, 220, 80)), video_duration=900, pad=10, max_duration=90)

        self.assertEqual((clip["start"], clip["end"]), (100, 190))

        # Weaker moments inside it don't take its place
        windows = self.fish((60, 80, 70), (100, 220, 95), (110, 120, 70), (225, 235, 70))
        [clip] = merge_windows(windows, video_duration=900, pad=10, max_duration=90)
        self.assertEqual((clip["start"], clip["end"], clip["score"]), (100, 190, 95))

    def test_nearby_moments_are_joined_only_while_they_fit(self):
        windows = self.fish((100, 120, 80), (150, 170, 90), (200, 220, 85))

        clips = merge_windows(windows, video_duration=900, pad=10, merge_gap=60, max_duration=90)

        self.assertEqual([spans(clip) for clip in clips], [[(90, 130), (140, 180)], [(190, 230)]])
        # The best moment counts, not the total
        self.assertEqual([clip["score"] for clip in clips], [90, 85])

    def test_analyzer_can_be_set_in_the_environment(self):
        code = "from fishing_highlights.cli import parse_args; print(parse_args({}).analyzer)"
        video = ["--video", "video.mp4"]
        cases = [
            ("rekog", video, "rekognition"),
            ("", video, "gemini"),
            ("rekognition", video + ["--analyzer", "gemini"], "gemini"),
        ]
        for value, args, expected in cases:
            with self.subTest(value=value, args=args):
                env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "FISHING_HIGHLIGHTS_ANALYZER": value}
                run = subprocess.run(
                    [sys.executable, "-c", code.format(args)], env=env, capture_output=True, text=True, check=True
                )
                self.assertEqual(run.stdout.strip(), expected)

    def test_analyzer_aliases_and_output_paths(self):
        self.assertEqual(normalize_analyzer("rekog"), "rekognition")
        self.assertEqual(normalize_analyzer("pegasus"), "twelvelabs")
        self.assertEqual(
            default_output_path(Path("vids/live_fishing.mp4"), "gemini"),
            Path("json_results/live_fishing_gemini_result.json"),
        )

    def test_model_argument_preserves_legacy_wrapper_behavior(self):
        unified_args = parse_args(["--video", "video.mp4", "--model", "gemini"])
        gemini_args = parse_args(
            ["--video", "video.mp4", "--model", "gemini-3.1-flash-lite"],
            default_analyzer="gemini",
        )

        self.assertEqual(unified_args.analyzer, "gemini")
        self.assertEqual(gemini_args.analyzer, "gemini")
        self.assertEqual(gemini_args.model_name, "gemini-3.1-flash-lite")

    def test_gemini_file_processing_failure_is_retryable(self):
        self.assertTrue(is_retryable_gemini_error(RuntimeError("Gemini file processing failed")))


class AnalysisWindowTests(unittest.TestCase):
    def test_default_windows_never_skip_video(self):
        for analyzer in ("gemini", "twelvelabs", "rekognition"):
            for window in (None, 10, 130):
                if analyzer == "gemini" and window == 10:
                    continue
                with self.subTest(analyzer=analyzer, window=window):
                    settings = apply_analyzer_defaults(AnalysisSettings(analyzer, window_seconds=window))
                    self.assertLessEqual(settings.stride_seconds, settings.window_seconds)

    def test_settings_that_skip_video_or_split_catches_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "skip"):
            apply_analyzer_defaults(AnalysisSettings("twelvelabs", window_seconds=10, stride_seconds=15))
        with self.assertRaisesRegex(ValueError, "whole catches"):
            apply_analyzer_defaults(AnalysisSettings("gemini", window_seconds=10))


def reply(**times):
    return {"catches": [{"bite": None, "landed": None, "best_look": None, "end": None, **times}]}


def catch(bite, landed, end, best_look=None, interest=50):
    return {
        "type": catch_type(bite, landed), "bite": bite, "landed": landed, "best_look": best_look,
        "end": end, "summary": "", "bite_evidence": "", "interest": interest,
    }


class GeminiCatchTests(unittest.TestCase):
    def read(self, **times):
        [found] = read_catches(reply(**times), offset=600, duration=240)
        return found["type"], found["bite"], found["landed"], found["best_look"], found["end"]

    def test_parse_time(self):
        self.assertEqual(parse_time("02:10.5"), 130.5)
        self.assertEqual(parse_time("1:02:03"), 3723)
        for value in (None, "", "null", "130.5", "about 2:10"):
            with self.subTest(value=value):
                self.assertIsNone(parse_time(value))

    def test_times_are_moved_to_the_original_video(self):
        self.assertEqual(
            self.read(bite="01:31.0", landed="01:58.2", best_look="03:30.4", end="03:52.0"),
            ("full_catch", 691, 718.2, 810.4, 832),
        )

    def test_unusable_times_are_dropped_and_the_rest_kept(self):
        # Landed before the bite, or after the video ends
        self.assertEqual(self.read(bite="01:00", landed="00:30", end="02:00"), ("lost_fish", 660, None, None, 720))
        self.assertEqual(self.read(bite="01:00", landed="09:00", end="02:00"), ("lost_fish", 660, None, None, 720))
        # Best look before landing, end before landing
        self.assertEqual(
            self.read(bite="01:00", landed="01:30", best_look="01:10", end="01:20"),
            ("full_catch", 660, 690, None, 840),
        )
        self.assertEqual(read_catches(reply(end="01:00"), 0, 240), [])
        self.assertEqual(read_catches({"catches": []}, 0, 240), [])

    def test_fish_already_hooked_when_a_later_scan_starts_has_no_bite(self):
        start = reply(bite="00:00.0", landed="00:55", end="02:00")

        self.assertEqual([c["bite"] for c in read_catches(start, offset=120, duration=240)], [None])
        # Nothing comes before the first scan, so there it can be a real bite
        self.assertEqual([c["bite"] for c in read_catches(start, offset=0, duration=240)], [0])

    def test_same_catch_in_two_scans_is_kept_once_from_the_fuller_view(self):
        early = catch(130, 200, 239)
        late = catch(131, 201, 290, best_look=270)

        self.assertEqual(merge_scans([(240, [early]), (360, [late])]), [late])

    def test_scan_that_starts_mid_catch_does_not_add_a_second_catch(self):
        whole = catch(100, 118, 200, best_look=170)

        for seen_late in (catch(None, 121, 200), catch(None, 170, 199)):
            with self.subTest(seen_late=seen_late):
                self.assertEqual(merge_scans([(240, [whole]), (360, [seen_late])]), [whole])

    def test_release_seen_only_by_the_later_scan_ends_the_catch(self):
        whole = catch(113, 175, 235, best_look=228)  # this scan stops before the release

        self.assertEqual(merge_scans([(240, [whole]), (360, [catch(None, 175, 262)])]), [{**whole, "end": 262}])
        # The other scan doesn't know the ending when it sees none, or when it takes the fish for a lost one
        for unsure in (catch(None, 175, 360), catch(114, None, 262)):
            with self.subTest(unsure=unsure):
                self.assertEqual(merge_scans([(240, [whole]), (360, [unsure])]), [whole])

    def test_different_fish_are_all_kept_in_order(self):
        first, lost, second = catch(20, 40, 60), catch(80, None, 90), catch(150, 170, 200)

        self.assertEqual(merge_scans([(240, [second, first]), (360, [lost])]), [first, lost, second])

    def test_only_temporary_errors_are_retried(self):
        for message, expected_calls in (("503 unavailable", 3), ("invalid api key", 1)):
            calls = []

            def fail():
                calls.append(1)
                raise RuntimeError(message)

            with self.subTest(message=message), self.assertRaises(RuntimeError):
                call_with_retries(fail, retries=3, sleep_seconds=0)
            self.assertEqual(len(calls), expected_calls)

    def test_waits_as_long_as_the_server_asks(self):
        replies = iter([RuntimeError("429 quota exceeded. Please retry in 3.9s."), "ok"])

        def call():
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        with mock.patch("fishing_highlights.analyzers.gemini.time.sleep") as sleep:
            self.assertEqual(call_with_retries(call, retries=3, sleep_seconds=0), "ok")
        sleep.assert_called_once_with(4.9)

    def test_waits_longer_each_time_but_never_more_than_a_minute(self):
        call = mock.Mock(side_effect=RuntimeError("503 unavailable"))

        with mock.patch("fishing_highlights.analyzers.gemini.time.sleep") as sleep:
            with self.assertRaises(RuntimeError):
                call_with_retries(call, retries=5, sleep_seconds=1)
        self.assertEqual([wait.args[0] for wait in sleep.call_args_list], [4, 16, 60, 60])

    def test_gives_up_when_the_wait_would_be_very_long(self):
        call = mock.Mock(side_effect=RuntimeError("429 daily quota exceeded. Please retry in 40000s."))

        with mock.patch("fishing_highlights.analyzers.gemini.time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "daily quota"):
                call_with_retries(call, retries=3, sleep_seconds=1)
        sleep.assert_not_called()

    def read_two(self, first, second):
        data = {"catches": reply(**first)["catches"] + reply(**second)["catches"]}
        return [(c["bite"], c["landed"], c["best_look"], c["end"]) for c in read_catches(data, 0, 240)]

    def test_same_fish_listed_again_without_a_bite_is_joined(self):
        # A real reply: the trout was listed once in the net and again in the angler's hand
        netted = {"bite": "01:13", "landed": "02:15", "best_look": "02:17", "end": "02:22"}
        held = {"landed": "03:04", "best_look": "03:09", "end": "03:42"}

        self.assertEqual(self.read_two(netted, held), [(73, 135, 189, 222)])

    def test_joining_never_takes_a_best_look_from_before_the_landing(self):
        whole = {"bite": "00:10", "landed": "02:00", "end": "02:30"}
        confused = {"landed": "01:00", "best_look": "01:05", "end": "01:10"}

        self.assertEqual(self.read_two(whole, confused), [(10, 120, None, 150)])

    def test_next_fish_is_not_joined(self):
        first = {"bite": "00:10", "landed": "00:30", "end": "00:50"}

        self.assertEqual(len(self.read_two(first, {"bite": "01:20", "landed": "01:40", "end": "01:50"})), 2)
        self.assertEqual(len(self.read_two(first, {"landed": "03:00", "end": "03:20"})), 2)

    def test_catches_are_rated_in_order(self):
        asked = []

        def ask_gemini(prompt, schema):
            asked.append(prompt)
            return {"ratings": [70, 40]}

        rated = rate_catches(ask_gemini, [catch(673, 735, 822), catch(None, 850, 860)], offset=600)

        self.assertEqual([c["interest"] for c in rated], [70, 40])
        self.assertIn("1. 01:13 to 03:42", asked[0])
        self.assertIn("2. 04:10 to 04:20", asked[0])
        # Nothing to rate means no question, and a muddled answer means ordinary scores
        self.assertEqual(rate_catches(None, [], offset=0), [])
        self.assertEqual([c["interest"] for c in rate_catches(ask_gemini, [catch(1, 2, 3)], 0)], [50])

    def test_long_fight_split_between_two_scans_is_one_full_catch(self):
        # The first scan ends before the landing and the second starts after the bite
        bite_only, landing_only = catch(110, None, 240), catch(None, 243, 300, best_look=270)

        for scans in ([(240, [bite_only]), (360, [landing_only])], [(360, [landing_only]), (240, [bite_only])]):
            [found] = merge_scans(scans)
            self.assertEqual(
                (found["type"], found["bite"], found["landed"], found["best_look"], found["end"]),
                ("full_catch", 110, 243, 270, 300),
            )

    def test_bite_after_a_landing_is_the_next_fish(self):
        landed, next_bite = catch(None, 98, 213), catch(136, None, 213)

        self.assertEqual(merge_scans([(240, [landed]), (240, [next_bite])]), [landed, next_bite])

    def test_joining_scans_never_puts_the_bite_after_the_landing(self):
        [found] = merge_scans([(240, [catch(123, None, 150)]), (240, [catch(None, 120, 150)])])

        self.assertNotEqual(found["type"], "full_catch")

    def test_unreadable_replies_are_retried(self):
        for text in (None, "", '{"catches": [{"bite": "01:'):
            with self.subTest(text=text), self.assertRaises(GeminiReplyError) as caught:
                parse_json(text)
            self.assertTrue(is_retryable_gemini_error(caught.exception))

    def test_fish_that_got_away_is_shown_from_the_bite_to_the_reaction(self):
        [clip] = build_catch_clips([catch(200, None, 230)], 926, max_duration=90)

        self.assertEqual((clip["event_types"], spans(clip)), (["lost_fish"], [(197, 233)]))

    def test_long_fight_that_is_lost_keeps_the_bite_and_the_loss(self):
        [clip] = build_catch_clips([catch(100, None, 300)], 926, max_duration=90)

        self.assertEqual(spans(clip), [(97, 142), (258, 303)])

    def test_fish_lost_as_the_video_ends(self):
        [clip] = build_catch_clips([catch(80, None, 100)], 100, max_duration=90)

        self.assertEqual(spans(clip), [(77, 100)])

    def test_catch_without_a_visible_bite_starts_just_before_the_landing(self):
        [clip] = build_catch_clips([catch(None, 130, 160)], 926, max_duration=90)

        self.assertEqual((clip["event_types"], spans(clip)), (["partial_catch"], [(127, 155)]))

    def test_clips_are_ranked_by_kind_then_interest(self):
        clips = build_catch_clips(
            [catch(10, 20, 40, interest=60), catch(100, None, 120, interest=95),
             catch(None, 200, 220, interest=70), catch(300, 320, 340, interest=80)],
            926, max_duration=90,
        ) + build_story_clips([story(500, 520, 65), story(600, 620, 99)])

        ranked = rank_clips(clips)

        self.assertEqual([clip["rank"] for clip in ranked], [1, 2, 3, 4, 5, 6])
        self.assertEqual(
            [(clip["event_types"][0], clip["interest"]) for clip in ranked],
            [("full_catch", 80), ("full_catch", 60), ("lost_fish", 95), ("partial_catch", 70),
             ("tip", 99), ("tip", 65)],
        )


class SecondLookTests(unittest.TestCase):
    def part_opener(self, answer):
        """Stands in for Gemini. Remembers which parts of the video it was shown."""
        shown = []

        @contextmanager
        def open_part(start, end):
            shown.append((start, end))
            yield lambda prompt, schema: answer(start, end)

        return open_part, shown

    def fight(self, bite):
        """Answers like Gemini would for a fish hooked at this time."""
        def answer(start, end):
            return {
                "at_start": "fighting a fish" if bite < start else "something else", "bite_evidence": "the rod bends",
                "bite": "%02d:%02d" % divmod(bite - start, 60) if start <= bite < end else None,
            }

        return self.part_opener(answer)

    def test_looks_back_until_it_finds_the_bite_of_a_long_fight(self):
        open_part, shown = self.fight(bite=317)

        self.assertEqual(find_bite(open_part, 630, 0), (317, "the rod bends"))
        self.assertEqual(shown, [(540, 630), (460, 550), (380, 470), (300, 390)])

    def test_earliest_bite_of_several_answers_is_used(self):
        answers = iter(["00:23.1", None, "00:17.3"])
        open_part, _ = self.part_opener(
            lambda *_: {"at_start": "something else", "bite_evidence": "", "bite": next(answers)}
        )

        self.assertEqual(find_bite(open_part, 90, 0), (17.3, ""))

    def test_never_looks_before_the_previous_landing(self):
        open_part, shown = self.fight(bite=100)

        self.assertIsNone(find_bite(open_part, 200, 125))
        self.assertEqual(shown, [(125, 200)])
        # Too little room for a fight
        self.assertIsNone(find_bite(open_part, 3, 0))
        self.assertEqual(len(shown), 1)

    def test_gives_up_when_no_bite_is_seen_or_the_fight_never_seems_to_start(self):
        for at_start, looks in (("something else", 1), ("fighting a fish", gemini.MAX_LOOK_BACKS)):
            with self.subTest(at_start=at_start):
                open_part, shown = self.part_opener(
                    lambda *_: {"at_start": at_start, "bite_evidence": "", "bite": None}
                )
                self.assertIsNone(find_bite(open_part, 9000, 0))
                self.assertEqual(len(shown), looks)

    def test_landing_and_unfinished_fight_become_one_full_catch(self):
        # One scan saw the bite but ran out before the landing, two parts later
        before, unfinished, landing = catch(20, 40, 60), catch(317, None, 480), catch(None, 630, 646, best_look=636)
        open_part, _ = self.fight(bite=317)

        with mock.patch("builtins.print"):
            found = add_missing_bites([before, unfinished, landing], open_part)

        self.assertEqual(
            [(c["type"], c["bite"], c["landed"], c["best_look"], c["end"]) for c in found],
            [("full_catch", 20, 40, None, 60), ("full_catch", 317, 630, 636, 646)],
        )

    def test_landing_stays_when_its_bite_is_not_found(self):
        landing = catch(None, 630, 646)
        open_part, _ = self.part_opener(lambda *_: {"at_start": "something else", "bite_evidence": "", "bite": None})

        with mock.patch("builtins.print"):
            self.assertEqual(add_missing_bites([landing], open_part), [landing])

    def test_only_catches_that_hold_up_on_a_second_look_are_kept(self):
        for found, hooked, who, kept in (
            (catch(100, 130, 150), True, "main angler", True),
            (catch(None, 130, 150), True, "main angler", True),
            (catch(100, 130, 150), False, "nobody", False),  # animals swimming past
            (catch(100, 130, 150), False, "someone else", False),  # a friend's fish
            (catch(100, 130, 150), True, "nobody", False),
            (catch(100, None, 150), True, "nobody", True),  # got away, as reported
        ):
            with self.subTest(found=found, hooked=hooked, who=who), mock.patch("builtins.print"):
                open_part, shown = self.part_opener(
                    lambda *_: {"what_happens": "", "hooked": hooked, "who_lands_it": who}
                )
                self.assertIs(is_real_catch(found, open_part, duration=152), kept)
                self.assertEqual(shown, [((found["bite"] or found["landed"]) - 10, 152)])


class GeminiScanTests(unittest.TestCase):
    """Runs the whole scan with a stand-in for Gemini."""

    def analyze(self, duration, answer, delete_error=None):
        asked = []

        def ask(client, uploaded, model, prompt, schema):
            kind = next(iter(schema["properties"]))
            asked.append((uploaded.start, kind))
            return answer(uploaded.start, kind)

        client = mock.Mock()
        client.files.delete.side_effect = delete_error
        google = types.ModuleType("google")
        google.genai = types.SimpleNamespace(Client=lambda **_: client, types=mock.Mock())
        cuts = []
        with (
            mock.patch.dict(sys.modules, {"google": google, "google.genai": google.genai}),
            mock.patch.dict("os.environ", {"GEMINI_API_KEY": "test"}),
            mock.patch.object(gemini, "get_video_duration", return_value=duration),
            mock.patch.object(gemini, "cut_clip", side_effect=lambda v, o, start, length: cuts.append(start)),
            mock.patch.object(
                gemini, "upload_clip",
                side_effect=lambda *_: types.SimpleNamespace(name="files/x", start=cuts[-1]),
            ),
            mock.patch.object(gemini, "ask", side_effect=ask),
            mock.patch("builtins.print"),
        ):
            settings = apply_analyzer_defaults(AnalysisSettings("gemini", sleep_seconds=0))
            result = gemini.analyze_video(Path("trip.mp4"), settings)
        self.assertEqual(client.files.delete.call_count, len(cuts))
        return result, asked

    def answer(self, start, kind):
        """A fish bites at 1:53 and is landed at 2:55. A tip is told at 5:17."""
        if kind == "ratings":
            return {"ratings": [80]}
        if kind == "what_happens":
            return {"what_happens": "", "hooked": True, "who_lands_it": "main angler"}
        if kind == "catches":
            if start == 0:
                return reply(bite="01:53", landed="02:55", best_look="03:48", end="03:59")
            # The second scan starts mid-fight and wrongly calls that moment the bite
            return reply(bite="00:00", landed="00:55", best_look="01:48", end="02:22") if start == 120 else {"catches": []}
        if start == 0:
            return {"stories": []}
        return {"stories": [{
            "start": "%02d:%02d" % divmod(317 - start, 60), "end": "%02d:%02d" % divmod(330 - start, 60),
            "kind": "tip", "title": "Move", "quote": "", "opening": "", "closing": "", "interest": 70,
        }]}

    def test_full_scan_finds_each_highlight_once_at_the_right_time(self):
        result, asked = self.analyze(400, self.answer)

        [found] = result["catches"]
        self.assertEqual((found["type"], found["bite"], found["landed"], found["interest"]), ("full_catch", 113, 175, 80))
        self.assertEqual([(s["start"], s["end"]) for s in result["stories"]], [(317, 330)])
        self.assertEqual(
            asked,
            [(0, "catches"), (0, "ratings"), (0, "stories"), (120, "catches"), (120, "ratings"),
             (120, "stories"), (240, "catches"), (240, "stories"), (103, "what_happens")],
        )

    def test_false_catch_is_dropped_and_a_long_fight_is_shown_from_its_bite(self):
        def answer(start, kind):
            """Porpoises swim past at 1:00. A fish bites at 5:17 and is landed at 10:30, but no scan sees the bite."""
            if kind == "ratings":
                return {"ratings": [95]}
            if kind == "stories":
                return {"stories": []}
            if kind == "what_happens":
                real = start > 60
                return {"what_happens": "", "hooked": real, "who_lands_it": "main angler" if real else "nobody"}
            if kind == "at_start":
                already_on = start > 317
                return {
                    "at_start": "fighting a fish" if already_on else "something else", "bite_evidence": "",
                    "bite": None if already_on else "%02d:%02d" % divmod(317 - start, 60),
                }
            if start == 0:
                return reply(bite="01:00", landed="01:15", end="01:20")
            if start == 360:
                return reply(bite="00:00", end="04:00")  # still fighting: no bite, no landing
            return reply(landed="%02d:%02d" % divmod(630 - start, 60), end="%02d:%02d" % divmod(646 - start, 60)) \
                if start in (480, 600) else {"catches": []}

        result, asked = self.analyze(700, answer)

        [found] = result["catches"]
        self.assertEqual((found["type"], found["bite"], found["landed"], found["end"]), ("full_catch", 317, 630, 646))
        self.assertEqual(
            asked[-8:],
            [(50, "what_happens"), (620, "what_happens"), (540, "at_start"), (460, "at_start"),
             (380, "at_start")] + [(300, "at_start")] * 3,
        )

    def test_failing_to_delete_an_upload_does_not_lose_the_results(self):
        result, _ = self.analyze(200, self.answer, delete_error=RuntimeError("503"))

        self.assertEqual(len(result["catches"]), 1)

    def test_video_with_nothing_in_it(self):
        result, _ = self.analyze(200, lambda start, kind: {kind: []})

        self.assertEqual((result["catches"], result["stories"]), ([], []))


class RekognitionUploadTests(unittest.TestCase):
    """Runs the Rekognition analyzer with a stand-in for AWS."""

    def analyze(self, status="SUCCEEDED", delete_error=None):
        s3, rekog = mock.Mock(), mock.Mock()
        s3.delete_object.side_effect = delete_error
        rekog.start_label_detection.return_value = {"JobId": "job"}
        rekog.get_label_detection.return_value = {
            "JobStatus": status,
            "Labels": [{"Timestamp": 12000, "Label": {"Name": "Fish", "Confidence": 99}}],
        }
        modules = {name: types.ModuleType(name) for name in ("boto3", "boto3.s3", "boto3.s3.transfer", "botocore", "botocore.config")}
        modules["boto3"].client = lambda name, **_: {"s3": s3, "rekognition": rekog}[name]
        modules["boto3.s3.transfer"].TransferConfig = modules["botocore.config"].Config = mock.Mock()
        settings = apply_analyzer_defaults(AnalysisSettings("rekognition", bucket="bucket"))
        try:
            with mock.patch.dict(sys.modules, modules), mock.patch("builtins.print"):
                return rekognition.analyze_video(Path("trip.mp4"), settings)
        finally:
            uploaded_key = s3.upload_file.call_args.args[2]
            s3.delete_object.assert_called_once_with(Bucket="bucket", Key=uploaded_key)

    def test_upload_is_deleted_after_a_run(self):
        self.assertEqual(self.analyze()["candidate_highlights"][0]["start_sec"], 5)

    def test_upload_is_deleted_when_the_job_fails(self):
        with self.assertRaisesRegex(RuntimeError, "job failed"):
            self.analyze(status="FAILED")

    def test_failing_to_delete_the_upload_does_not_lose_the_results(self):
        result = self.analyze(delete_error=RuntimeError("AccessDenied"))

        self.assertEqual(len(result["candidate_highlights"]), 1)


class CaptionFfmpegTests(unittest.TestCase):
    def find(self, *filter_lists):
        """Look on a PATH with one fake FFmpeg for each list of filters."""
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp) / "empty"]
            for index, filters in enumerate(filter_lists):
                folders.append(Path(tmp) / str(index))
                folders[-1].mkdir()
                program = folders[-1] / "ffmpeg"
                program.write_text(f"#!/bin/sh\necho ' .. {filters}   V->V   Some text about subtitles '\n")
                program.chmod(0o755)
            with mock.patch.dict("os.environ", {"PATH": os.pathsep.join(map(str, folders))}):
                return Path(find_caption_ffmpeg()).parent.name

    def test_skips_an_ffmpeg_that_cannot_draw_subtitles(self):
        self.assertEqual(self.find("overlay", "subtitles", "subtitles"), "1")

    def test_says_what_is_missing_when_none_can(self):
        for found in ([], ["overlay"]):
            with self.subTest(found=found), self.assertRaisesRegex(RuntimeError, "subtitles filter"):
                self.find(*found)


class CaptionTextTests(unittest.TestCase):
    def test_leaves_out_text_whisper_is_not_confident_about(self):
        def line(text, confidence):
            return {"start": 0, "end": 1, "text": text, "no_speech_prob": 0.2, "avg_logprob": confidence}

        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "clip.srt"
            self.assertTrue(write_srt([line("nonsense", -5.2), line("Nice fish.", -0.7)], srt))
            text = srt.read_text()
            self.assertFalse(write_srt([line("nonsense", -5.2)], srt))
        self.assertIn("Nice fish.", text)
        self.assertNotIn("nonsense", text)


class CaptionLanguageTests(unittest.TestCase):
    def languages_used(self, *guesses, multilingual=True):
        """Caption one fake clip per guess, and return the language Whisper was given for each."""
        model = mock.MagicMock(is_multilingual=multilingual)
        model.detect_language.side_effect = [(None, guess) for guess in guesses]
        model.transcribe.return_value = {"segments": []}
        whisper = mock.MagicMock()
        whisper.load_model.return_value = model
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(sys.modules, {"whisper": whisper}),
            mock.patch("fishing_highlights.pipeline.captioning.find_caption_ffmpeg"),
            mock.patch("builtins.print"),
        ):
            for index in range(len(guesses)):
                (Path(tmp) / f"{index}.mp4").touch()
            caption_directory(tmp)
        return [call.kwargs["language"] for call in model.transcribe.call_args_list]

    def test_an_unsure_clip_gets_the_language_of_the_others(self):
        noisy = {"es": 0.17, "pt": 0.13, "en": 0.05}

        self.assertEqual(self.languages_used({"en": 0.97, "es": 0.01}, noisy), ["en", "en"])
        self.assertEqual(self.languages_used(noisy, noisy, {"en": 0.97, "es": 0.01}), ["en"] * 3)

    def test_other_languages_still_work(self):
        self.assertEqual(self.languages_used({"es": 0.9, "en": 0.05}, {"en": 0.3, "es": 0.2}), ["es", "es"])

    def test_english_only_models_are_not_asked_for_a_language(self):
        self.assertEqual(self.languages_used({}, multilingual=False), ["en"])


def story(start, end, interest=70, title=""):
    return {"type": "tip", "start": start, "end": end, "interest": interest, "title": title, "quote": "",
            "opening": "", "closing": ""}


class StoryTests(unittest.TestCase):
    def test_reads_times_and_drops_stories_of_the_wrong_length(self):
        def item(start, end):
            return {"start": start, "end": end, "kind": "tip", "interest": 70, "title": "Move", "quote": "Q",
                    "opening": "O", "closing": "C"}

        data = {"stories": [
            item("01:00", "01:12.5"), item("01:00", "01:04"), item("01:00", "02:30"),
            item("02:00", "01:00"), item("soon", "02:00"),
        ]}

        self.assertEqual(
            [(s["type"], s["start"], s["end"]) for s in read_stories(data, offset=600, duration=240)],
            [("tip", 660, 672.5)],
        )

    def test_keeps_the_best_version_of_each_story_and_at_most_three(self):
        heard = [story(10, 20, 65), story(9, 22, 75), story(50, 60, 61), story(80, 90, 90), story(100, 110, 62)]

        self.assertEqual([s["start"] for s in pick_stories(heard, [])], [80, 9, 100])

    def test_drops_weak_stories_and_talk_during_a_catch(self):
        heard = [story(10, 20, 45), story(110, 125), story(205, 215)]

        self.assertEqual(pick_stories(heard, [catch(100, 130, 200)]), [story(205, 215)])

    def spoken(self, text, start=100.0):
        """Half a second per word, with a pause of 2s wherever the text has a |."""
        words = []
        for word in text.split():
            if word == "|":
                start += 2
            else:
                words.append((word, start, start + 0.4))
                start += 0.5
        return words

    def test_sentences_end_at_punctuation_or_a_long_pause(self):
        sentences = split_sentences(self.spoken("Nice fish. Move spots | Welcome in"))

        self.assertEqual(
            [" ".join(word[0] for word in sentence) for sentence in sentences],
            ["Nice fish.", "Move spots", "Welcome in"],
        )
        self.assertEqual(split_sentences([]), [])

    def test_story_edges_follow_the_quoted_words_not_the_rough_times(self):
        words = self.spoken(
            "Nice, dude. Sometimes I have dreams about big fish too, man. It keeps me up "
            "when I'm trying to sleep. Ricardo, welcome in."
        )
        rough = {
            "start": 98, "end": 113,
            "opening": "Sometimes, I have dreams about big fish too.",
            "closing": "It keeps me up when I am trying to sleep.",
        }

        # "Sometimes" is the 3rd word and "sleep." the 20th
        self.assertEqual(find_story_edges(rough, words), (101, 109.9))

    def test_missing_punctuation_does_not_stretch_a_story(self):
        words = self.spoken(
            "welcome back buddy that was a good one sometimes I dream about big fish at night "
            "when I try to sleep welcome in from Puerto Rico how are you doing"
        )
        rough = {
            "start": 103, "end": 111,
            "opening": "Sometimes I dream about big fish at night.", "closing": "When I try to sleep.",
        }

        # "sometimes" is the 9th word and "sleep" the 21st
        self.assertEqual(find_story_edges(rough, words), (104, 110.4))

    def test_repeated_words_use_the_closest_time(self):
        words = self.spoken("It is the best part. | | It is the best part. | | It is the best part.")
        rough = {"start": 106, "end": 109, "opening": "It is the best part.", "closing": "It is the best part."}

        self.assertEqual(find_story_edges(rough, words), (106.5, 108.9))

    def test_story_edges_stay_put_when_the_words_are_not_found(self):
        rough = {"start": 100, "end": 120, "opening": "Something else entirely", "closing": ""}

        for words in ([], self.spoken("Welcome in buddy. Thank you guys.")):
            with self.subTest(words=len(words)):
                self.assertEqual(find_story_edges(rough, words), (100, 120))

    def test_story_clip_is_one_piece(self):
        [clip] = build_story_clips([story(10, 22.5, title="Move spots")])

        self.assertEqual((spans(clip), clip["duration"], clip["summary"]), ([(10, 22.5)], 12.5, "Move spots"))


def spans(clip):
    return [(segment["start"], segment["end"]) for segment in clip["segments"]]


class CatchClipTests(unittest.TestCase):
    def test_short_catch_is_one_piece_from_before_the_bite_to_the_result(self):
        clip = build_catch_clip(bite=730.5, landed=758, end=865, video_duration=926)

        self.assertEqual(spans(clip), [(727.5, 783)])
        self.assertEqual(clip["duration"], 55.5)

    def test_long_catch_loses_only_the_middle_of_the_reeling(self):
        clip = build_catch_clip(bite=100, landed=300, end=400, video_duration=926)

        # 3s lead-in + 25s result leaves 62s of reeling: 31s from each end
        self.assertEqual(spans(clip), [(97, 131), (269, 325)])
        self.assertEqual(clip["duration"], 90)

    def test_barely_long_catch_ends_earlier_instead_of_jumping(self):
        clip = build_catch_clip(bite=112.8, landed=175, end=272, video_duration=926)

        self.assertEqual(spans(clip), [(109.8, 199.8)])

    def test_short_result_is_never_trimmed_away(self):
        clip = build_catch_clip(bite=100, landed=188, end=190, video_duration=926)

        self.assertEqual(clip["end"], 190)
        self.assertEqual(len(clip["segments"]), 2)
        self.assertAlmostEqual(clip["duration"], 90)

    def test_result_jumps_ahead_to_a_later_best_look(self):
        for end in (219, 221.9):
            with self.subTest(end=end):
                clip = build_catch_clip(bite=100, landed=130, end=end, video_duration=926, best_look=200)
                # 6s of landing + 19s of the best look = 25s of result
                self.assertEqual(spans(clip), [(97, 136), (200, 219)])

    def test_result_also_jumps_to_a_release_long_after_the_best_look(self):
        clip = build_catch_clip(bite=100, landed=130, end=300, video_duration=926, best_look=200)

        # 6s of landing + 9s of the best look + the last 10s = 25s of result
        self.assertEqual(spans(clip), [(97, 136), (200, 209), (290, 300)])

    def test_barely_long_catch_keeps_the_whole_release(self):
        clip = build_catch_clip(bite=100, landed=164, end=300, video_duration=926, best_look=200)

        self.assertEqual(spans(clip), [(97, 170), (200, 207), (290, 300)])
        self.assertEqual(clip["duration"], 90)

    def test_result_does_not_jump_when_the_best_look_is_already_close(self):
        for best_look in (130, 134, 138.9):
            with self.subTest(best_look=best_look):
                clip = build_catch_clip(100, 130, 300, 926, best_look=best_look)
                self.assertEqual(spans(clip), [(97, 155)])

    def test_best_look_stops_when_the_result_is_over(self):
        clip = build_catch_clip(bite=100, landed=130, end=205, video_duration=926, best_look=200)

        self.assertEqual(spans(clip), [(97, 136), (200, 205)])

    def test_long_catch_can_cut_the_reeling_and_jump_to_the_best_look(self):
        for end, result in ((369, [(350, 369)]), (400, [(350, 359), (390, 400)])):
            with self.subTest(end=end):
                clip = build_catch_clip(bite=100, landed=300, end=end, video_duration=926, best_look=350)
                self.assertEqual(spans(clip), [(97, 131), (269, 306), *result])
                self.assertEqual(clip["duration"], 90)

    def test_best_look_outside_the_result_is_rejected(self):
        for best_look in (120, 300):
            with self.subTest(best_look=best_look), self.assertRaises(ValueError):
                build_catch_clip(100, 130, 300, 926, best_look=best_look)

    def test_clip_stays_inside_the_video(self):
        clip = build_catch_clip(bite=1, landed=10, end=30, video_duration=20)

        self.assertEqual(spans(clip), [(0, 20)])

    def test_impossible_times_and_settings_are_rejected(self):
        for bite, landed, end in ((50, 40, 60), (10, 40, 30), (-1, 5, 9), (10, 101, 110)):
            with self.subTest(bite=bite, landed=landed, end=end), self.assertRaises(ValueError):
                build_catch_clip(bite, landed, end, video_duration=100)

        with self.assertRaises(ValueError):
            build_catch_clip(10, 40, 60, 100, settings=CatchSettings(result_seconds=25, max_duration=28))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs FFmpeg")
class TrimVideoTests(unittest.TestCase):
    def test_cuts_start_on_the_exact_frame_and_join_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "source.mp4", Path(tmp) / "clip.mp4"
            # Red until 3.5s, then green until 7s, then blue, with a single keyframe at 0s
            subprocess.run(
                ["ffmpeg", "-v", "error"]
                + [arg for color in ("red", "lime", "blue")
                   for arg in ("-f", "lavfi", "-i", f"color={color}:size=64x64:rate=30:duration=3.5")]
                + ["-f", "lavfi", "-i", "sine=duration=10.5"]
                + ["-filter_complex", "[0][1][2]concat=n=3[v]", "-map", "[v]", "-map", "3:a"]
                + ["-g", "9999", "-sc_threshold", "0", "-pix_fmt", "yuv420p", str(source)],
                check=True,
            )

            trim_video(source, output, [{"start": 3.6, "duration": 1.5}, {"start": 7.1, "duration": 2}])

            self.assertAlmostEqual(get_video_duration(output), 3.5, delta=0.1)
            self.assertEqual(self.main_color(output, 0), "green")
            self.assertEqual(self.main_color(output, 1.3), "green")
            self.assertEqual(self.main_color(output, 1.7), "blue")
            self.assertEqual([path.name for path in Path(tmp).iterdir() if path != source], ["clip.mp4"])

    def test_highlights_are_made_in_order_for_every_kind_of_result(self):
        gemini_result = {
            "catches": [catch(2, None, 5, interest=90), catch(10, 14, 18, interest=40)],
            "stories": [{**story(20, 28), "type": "tip"}],
        }
        window = {"start_sec": 5, "end_sec": 9, "score": 90, "event_type": "fish_shown_on_camera"}
        older_result = {"candidate_highlights": [window]}

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=30",
                 "-pix_fmt", "yuv420p", str(source)],
                check=True,
            )
            made = {}
            for name, result in (("gemini", gemini_result), ("older", older_result), ("empty", {"catches": []})):
                with (
                    mock.patch("builtins.print"),
                    mock.patch(
                        "fishing_highlights.pipeline.trimming.align_stories", side_effect=lambda v, s, d: s
                    ),
                ):
                    create_highlights_from_result(source, result, output_dir=Path(tmp) / name)
                made[name] = sorted(path.name for path in (Path(tmp) / name).glob("*.mp4"))
            summary = json.loads((Path(tmp) / "gemini" / "highlight_summary.json").read_text())

        self.assertEqual(made["gemini"], [
            "highlight_01_full_catch_7s_to_18s.mp4",
            "highlight_02_lost_fish_0s_to_8s.mp4",
            "highlight_03_tip_20s_to_28s.mp4",
        ])
        self.assertEqual(made["older"], ["highlight_01_fish_shown_on_camera_0s_to_19s.mp4"])
        self.assertEqual(made["empty"], [])
        self.assertEqual([clip["rank"] for clip in summary["clips"]], [1, 2, 3])

    def test_rerun_replaces_only_the_clips_the_last_run_made(self):
        def result(*starts):
            return {"candidate_highlights": [
                {"start_sec": start, "end_sec": start + 2, "score": 70 + start, "event_type": "fish_shown_on_camera"}
                for start in starts
            ]}

        with tempfile.TemporaryDirectory() as tmp:
            source, folder = Path(tmp) / "source.mp4", Path(tmp) / "clips"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=30",
                 "-pix_fmt", "yuv420p", str(source)],
                check=True,
            )

            def run(*starts):
                with mock.patch("builtins.print"):
                    create_highlights_from_result(source, result(*starts), folder, TrimSettings(pad=1, merge_gap=0))
                return sorted(str(path.relative_to(folder)) for path in folder.rglob("*.mp4"))

            name = "highlight_{:02d}_fish_shown_on_camera_{}s_to_{}s.mp4".format
            # The best moment comes first
            self.assertEqual(run(5, 20), [name(1, 19, 23), name(2, 4, 8)])

            (folder / "captioned").mkdir()
            for path in ("my_own.mp4", "captioned/my_own.mp4", f"captioned/{Path(name(2, 4, 8)).stem}_captioned.mp4"):
                (folder / path).write_bytes(b"video")
            after = [name(1, 19, 23), "my_own.mp4", "captioned/my_own.mp4"]
            self.assertEqual(run(20), sorted(after))
            # Nothing found: the last good clips stay
            self.assertEqual(run(), sorted(after))

    def test_captions_are_drawn_on_the_video(self):
        try:
            ffmpeg = find_caption_ffmpeg()
        except RuntimeError as error:
            self.skipTest(str(error))
        with tempfile.TemporaryDirectory() as tmp:
            source, srt, output = Path(tmp) / "clip.mp4", Path(tmp) / "clip.srt", Path(tmp) / "captioned" / "clip.mp4"
            output.parent.mkdir()
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:size=320x180:rate=10:duration=2",
                 "-pix_fmt", "yuv420p", str(source)],
                check=True,
            )
            srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nNice fish\n\n")

            burn_captions(source, srt, output, margin_v=30, ffmpeg=ffmpeg)

            # White letters on blue while the caption shows, plain blue after it
            self.assertGreater(self.brightest(output, 0.5), 200)
            self.assertLess(self.brightest(output, 1.5), 100)

    def brightest(self, video, seconds):
        return max(subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(video), "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "gray", "-"],
            capture_output=True,
            check=True,
        ).stdout)

    def main_color(self, video, seconds):
        pixel = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(seconds), "-i", str(video), "-frames:v", "1",
             "-vf", "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True,
            check=True,
        ).stdout
        return max(zip(pixel, ("red", "green", "blue")))[1]


if __name__ == "__main__":
    unittest.main()
