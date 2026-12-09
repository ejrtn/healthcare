import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from agent import parse_tool_calls  # noqa: E402


def test_parse_tool_calls():
    ok = '<tool_call>\n{"name": "check_interaction", "arguments": {"drug_names": ["a", "b"]}}\n</tool_call>'
    calls, bad = parse_tool_calls(ok)
    assert not bad and calls == [{"name": "check_interaction", "arguments": {"drug_names": ["a", "b"]}}]
    assert parse_tool_calls("도구 없음") == ([], False)
    assert parse_tool_calls("<tool_call>{깨진 json}</tool_call>")[1] is True
