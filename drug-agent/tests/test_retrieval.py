import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from corpus import clean, text_hash  # noqa: E402
from intent import section_prior  # noqa: E402
from retrievers import char_ngrams, name_core  # noqa: E402


def test_name_core_strips_brackets():
    assert name_core("세라진정(세티리진염산염)[수출명: Cera tablet]") == "세라진정"
    assert name_core("마이드롭점안액(폴리데옥시(리보)뉴클레오티드)(1회용)") == "마이드롭점안액"
    assert name_core("판토-에이내복액") == "판토에이내복액"


def test_char_ngrams_ignore_spaces_and_symbols():
    assert char_ngrams("키토 실-츄") == ("키토", "토실", "실츄")


def test_clean_keeps_text_and_hash_ignores_spacing():
    assert clean("가\xa0나  다\n\n라") == "가 나 다\n라"
    assert text_hash("가 나") == text_hash("가  나")


def test_section_prior():
    assert "상호작용" in section_prior("아스피린이랑 같이 먹어도 돼요?")
    assert "보관법" in section_prior("냉장고에 넣어도 돼요?")
    assert "사용법" in section_prior("하루에 몇 번 먹어요?")
