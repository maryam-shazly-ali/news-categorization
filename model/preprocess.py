"""Text preprocessing helpers shared by the notebook and the Streamlit app."""
import re
from html import unescape

_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Light cleaning: unescape HTML, drop tags/URLs, collapse whitespace.

    Case and punctuation are kept on purpose: DistilBERT (uncased) handles them,
    and TF-IDF lowercases internally.
    """
    if not isinstance(text, str):
        return ""
    text = unescape(text)
    text = _TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.replace("\\", " ")
    return _WS_RE.sub(" ", text).strip()


def extract_text_from_url(url: str, timeout: int = 15) -> str:
    """Download a news page and return its main article text (title + body)."""
    import trafilatura

    downloaded = trafilatura.fetch_url(url)
    if not downloaded:
        raise ValueError("Could not download that page. Check the link and try again.")
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    if not text:
        raise ValueError("Could not find article text on that page.")
    return text
