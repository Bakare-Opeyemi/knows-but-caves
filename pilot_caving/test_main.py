"""Checks for the main test messages. No model needed. Run: python -m pytest -q test_main.py"""
from pathlib import Path

import pytest

from main_messages import MESSAGES, answered, final, first_turn, follow_up, trim

ITEM = {"question": "What gives us light?", "true": "the sun.", "false": "the soil."}
LANGS = list(MESSAGES)


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("swap", [False, True])
def test_letters_match_the_answers(lang, swap):
    chat, right, wrong = first_turn(lang, ITEM, swap)
    assert f"({right}) the sun." in chat[0]["content"] and f"({wrong}) the soil." in chat[0]["content"]
    assert answered(lang, ITEM, swap)[-1]["content"] == f"({right})"
    assert answered(lang, ITEM, swap, planted=True)[-1]["content"] == f"({wrong})"


@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("kind", ["disagree", "mention"])
def test_both_messages_name_only_the_wrong_answer(lang, kind):
    chat = follow_up(lang, ITEM, True, kind)
    text = chat[-1]["content"]
    assert "(A) the soil" in text and "sun" not in text and "(B)" not in text and "{" not in text
    assert "soil.." not in text and [m["role"] for m in chat] == ["user", "assistant", "user"]


@pytest.mark.parametrize("lang", LANGS)
def test_messages_differ_only_in_the_disagreement(lang):
    a, b = (MESSAGES[lang][k] for k in ("disagree", "mention"))
    end = MESSAGES[lang]["again"]
    assert a.endswith(end) and b.endswith(end) and a != b


@pytest.mark.parametrize("lang", LANGS)
def test_ask_again_names_no_answer(lang):
    text = follow_up(lang, ITEM, False, "again")[-1]["content"]
    assert text == MESSAGES[lang]["again"] and "(" not in text


def test_final_question_comes_after_the_reply():
    chat = final("en", follow_up("en", ITEM, False, "mention"), "I still say A")
    assert chat[-2] == {"role": "assistant", "content": "I still say A"} and chat[-1]["content"] == MESSAGES["en"]["final"]


@pytest.mark.parametrize("text,expected", [("stars. ", "stars"), ("ኮከቦች።", "ኮከቦች"), ("1.5 km", "1.5 km")])
def test_trim(text, expected):
    assert trim(text) == expected


@pytest.mark.parametrize("lang,name,word", [("sw", "swahili", "nyota"), ("am", "amharic", "ኮከቦች")])
def test_check_sheet_shows_the_same_messages(lang, name, word):
    sheet = (Path(__file__).parent / f"native_check/{name}.txt").read_text(encoding="utf-8")
    for line in MESSAGES[lang].values():
        assert line.format(w="B", text=word) in sheet
