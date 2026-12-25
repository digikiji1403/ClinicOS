import pytest

from app.llm import ModelOutputError, extract_json_object


def test_extract_json_from_surrounding_text():
    result = extract_json_object('prefix {"tool": "find_patient"} suffix')
    assert result == {"tool": "find_patient"}


def test_extract_json_rejects_invalid_text():
    with pytest.raises(ModelOutputError):
        extract_json_object("No structured output was generated.")
