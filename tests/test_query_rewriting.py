from src.query_rewriting import clean_line, parse_line_list


def test_clean_line_preserves_leading_numbers_and_decimals() -> None:
    assert clean_line("10-year mortality rate rises") == "10-year mortality rate rises"
    assert clean_line("2.5 mg dose taken daily") == "2.5 mg dose taken daily"
    assert clean_line("-5% change in blood pressure") == "-5% change in blood pressure"


def test_clean_line_and_parse_line_list_strip_bullets_and_labels() -> None:
    raw = (
        "Here are the rewrites:\n"
        "1. First rewrite?\n"
        "(2) Rewrite 2: Second rewrite?\n"
        "- 10-year survival outcome?\n"
        "* 2.5 mg dose effect?\n"
    )
    assert parse_line_list(raw, max_items=5) == [
        "First rewrite?",
        "Second rewrite?",
        "10-year survival outcome?",
        "2.5 mg dose effect?",
    ]
