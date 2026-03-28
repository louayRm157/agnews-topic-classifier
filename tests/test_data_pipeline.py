from src.data import clean_text, merge_title_description


def test_clean_text_removes_extra_spaces():
    text = "Hello   world\n\n this   is  a test"
    assert clean_text(text) == "Hello world this is a test"


def test_merge_title_description_creates_text_field():
    example = {"title": "Match ends", "description": "Team wins 3-1"}
    result = merge_title_description(example)
    assert "text" in result
    assert result["text"] == "Match ends Team wins 3-1"