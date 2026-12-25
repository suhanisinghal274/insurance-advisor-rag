"""Answer scoring, kept free of heavy imports so it can be tested and re-run on saved answers."""
import re
import unicodedata


def normalise(text):
    """Make keyword matching robust to formatting, not wording: models often write "25 %" with a
    narrow no-break space, or wrap numbers in **bold**. Different wording still counts as a miss."""
    text = unicodedata.normalize("NFKC", text).replace("*", "").lower()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"(\d) %", r"\1%", text)


def is_correct(test, answer, escalated):
    """Answerable: answered, with every expected keyword. Unanswerable: handed to a person."""
    if not test["answerable"]:
        return escalated
    return (not escalated) and all(normalise(k) in normalise(answer) for k in test["keywords"])
