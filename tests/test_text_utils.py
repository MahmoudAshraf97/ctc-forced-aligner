import pytest

from ctc_forced_aligner.alignment_utils import Segment, get_spans
from ctc_forced_aligner.text_utils import preprocess_text

BLANK = "<blank>"

CASES = [
    ("eng", "The U.S.-based firm, e.g. a start-up, grew."),
    ("eng", "He said: hello world."),
    ("cmn", "你好，世界。今天天气很好！"),
    ("zho", "你好，世界。今天天气很好！"),
    ("chi", "你好，世界。今天天气很好！"),
    ("jpn", "東京は、日本の首都です。"),
    ("ara", "اللغة العربية، هي أكثر اللغات السامية تحدثا."),
]


def fake_segments(tokens):
    """One frame per letter with a blank frame in between: the path a forced aligner
    returns for these targets."""
    letters = [c for c in " ".join(tokens).split(" ") if c]
    segments, t = [Segment(BLANK, 0, 0)], 1
    for c in letters:
        segments += [Segment(c, t, t), Segment(BLANK, t + 1, t + 1)]
        t += 2
    return segments


@pytest.mark.parametrize("language, text", CASES)
@pytest.mark.parametrize("star_frequency", ["segment", "edges"])
def test_no_empty_letters(language, text, star_frequency):
    tokens, _ = preprocess_text(text, romanize=False, language=language, star_frequency=star_frequency)
    for token in tokens:
        assert token == "" or "" not in token.split(" "), repr(token)


@pytest.mark.parametrize("language, text", CASES)
@pytest.mark.parametrize("star_frequency", ["segment", "edges"])
def test_get_spans_native_script(language, text, star_frequency):
    tokens, text_starred = preprocess_text(
        text, romanize=False, language=language, star_frequency=star_frequency
    )
    spans = get_spans(tokens, fake_segments(tokens), BLANK)
    assert len(spans) == len(tokens) == len(text_starred)


@pytest.mark.parametrize("language", ["cmn", "zho", "yue", "chi", "jpn"])
def test_unspaced_languages_split_per_character(language):
    _, text_starred = preprocess_text("你好世界", romanize=False, language=language, star_frequency="edges")
    assert text_starred == ["<star>", "你", "好", "世", "界", "<star>"]
