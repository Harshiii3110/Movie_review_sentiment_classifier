from utils.preprocessing import preprocess_text


def test_html_url_and_lowercase():
    assert preprocess_text("GREAT<br>Film! https://example.com") == "great film"


def test_negation_is_preserved():
    assert preprocess_text("I did not like this movie") == "not like movie"


def test_contraction_expansion():
    assert preprocess_text("I can't recommend this film") == "not recommend film"
