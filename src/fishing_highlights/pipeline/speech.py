"""Line up story clips with whole sentences, using Whisper on this computer."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

SENTENCE_PAUSE_SECONDS = 1.0  # a pause this long also ends a sentence, in case punctuation is missing
CONTEXT_SECONDS = 12  # speech to transcribe on each side of a story
PADDING_SECONDS = 0.25

# Gemini and Whisper write the same speech a little differently, so match a few words loosely
MATCH_WORDS = 5
MIN_MATCH = 0.7

# The quoted words can miss a word or two of their sentence. A sentence edge further away than this
# means Whisper left out the punctuation, so the quoted words are the better guide.
MAX_EXTEND_SECONDS = 1.5


def split_sentences(words):
    """Group (text, start, end) words into sentences."""
    sentences = [[]]
    for index, word in enumerate(words):
        sentences[-1].append(word)
        is_last = index + 1 == len(words)
        if not is_last and (
            word[0].endswith((".", "?", "!"))
            or words[index + 1][1] - word[2] >= SENTENCE_PAUSE_SECONDS
        ):
            sentences.append([])
    return [sentence for sentence in sentences if sentence]


def plain(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower().replace("-", " "))


def find_phrase(phrase, words, near):
    """Find where a phrase is spoken. Returns its (first, last) word positions, or None."""
    size = len(phrase)
    if not size:
        return None

    matches = []
    for first in range(len(words) - size + 1):
        spoken = words[first:first + size]
        score = SequenceMatcher(None, " ".join(phrase), plain(" ".join(w[0] for w in spoken))).ratio()
        if score >= MIN_MATCH:
            matches.append((score, abs((spoken[0][1] + spoken[-1][2]) / 2 - near), first))
    if not matches:
        return None

    # People repeat themselves: among equally good matches, take the one closest to Gemini's time
    best_score = max(matches)[0]
    _, first = min((distance, first) for score, distance, first in matches if score >= best_score - 0.05)
    return first, first + size - 1


def find_story_edges(story, words):
    """Return the start of the story's first sentence and the end of its last one.

    Gemini quotes speech well, but its times can be seconds off, so look for the quoted words.
    An edge whose words can't be found keeps Gemini's time.
    """
    sentence_of = [sentence for sentence in split_sentences(words) for _ in sentence]
    opening = find_phrase(plain(story["opening"]).split()[:MATCH_WORDS], words, story["start"])
    closing = find_phrase(plain(story["closing"]).split()[-MATCH_WORDS:], words, story["end"])
    start, end = story["start"], story["end"]
    if opening:
        word_start, sentence_start = words[opening[0]][1], sentence_of[opening[0]][0][1]
        start = sentence_start if word_start - sentence_start <= MAX_EXTEND_SECONDS else word_start
    if closing:
        word_end, sentence_end = words[closing[1]][2], sentence_of[closing[1]][-1][2]
        end = sentence_end if sentence_end - word_end <= MAX_EXTEND_SECONDS else word_end
    return (start, end) if start < end else (story["start"], story["end"])


def align_stories(video_path, stories, video_duration, model_name="base"):
    """Return the stories with starts and ends moved to sentence edges."""
    if not stories:
        return []

    import whisper
    from whisper.audio import SAMPLE_RATE

    model = whisper.load_model(model_name)
    audio = whisper.load_audio(str(video_path))
    aligned = []
    for story in stories:
        offset = max(0, story["start"] - CONTEXT_SECONDS)
        until = min(video_duration, story["end"] + CONTEXT_SECONDS)
        excerpt = audio[int(offset * SAMPLE_RATE):int(until * SAMPLE_RATE)]
        words = [
            (word["word"].strip(), offset + word["start"], offset + word["end"])
            for segment in model.transcribe(excerpt, word_timestamps=True)["segments"]
            for word in segment.get("words", [])
        ]
        start, end = find_story_edges(story, words)
        aligned.append(
            {
                **story,
                "start": round(max(0, start - PADDING_SECONDS), 2),
                "end": round(min(video_duration, end + PADDING_SECONDS), 2),
            }
        )
    return aligned
