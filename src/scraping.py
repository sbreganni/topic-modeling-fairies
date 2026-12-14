"""
Shared helpers for downloading web pages.

This file holds only the parts of scraping that are the same for every site:
downloading a page politely, saving it, and downloading a whole list of pages.
Anything that depends on one site's HTML (finding the tale links, pagination,
pulling out the story text) belongs in that site's notebook instead.

Use it from a notebook in notebooks/ like this:

    import sys
    sys.path.append("..")            # let Python find the src/ folder
    from src.scraping import PROJECT_ROOT, fetch, download_pages

Nothing in this file runs when you import it: it only defines things.
"""

import time
from pathlib import Path

import requests


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# Constants are written in CAPITALS by convention. That tells the reader
# "this is a setting, not something that changes while the program runs".

# Tells each website who is visiting. Some sites block requests that
# don't identify themselves, and it is polite to say who you are.
HEADERS = {"User-Agent": "Student NLP project (sofia.breganni@gmail.com)"}

# Seconds to wait after each download, so we don't overload the site.
DELAY_SECONDS = 2

# The project folder, worked out from where THIS file is.
#   __file__            -> .../folk-tales/src/scraping.py
#   .resolve()          -> the same, as a full absolute path
#   .parents[0]         -> .../folk-tales/src
#   .parents[1]         -> .../folk-tales          <- the project folder
# Building every path from PROJECT_ROOT means the paths are right no matter
# which folder you run your code from. Notebooks can import it too, which
# saves you writing "../" everywhere:
#   SOURCE_DIR = PROJECT_ROOT / "data" / "01_raw" / "kunos"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Downloading one page
# ---------------------------------------------------------------------------

def fetch(url, path):
    """Return the page at `url`, downloading it only if it isn't saved yet.

    The first time, the page is downloaded and saved to `path`.
    Every later time, it is read straight from `path` and the site is not
    contacted at all. So you can rerun your code as often as you like.

    Returns the page as bytes (raw data, not yet turned into text).
    BeautifulSoup accepts bytes and works out the text encoding by itself,
    which is safer than guessing it ourselves: older sites don't always use
    UTF-8, and a wrong guess turns letters like "ú" into "Ãº".
    """
    path = Path(path)  # accept a plain string too, not only a Path

    # Already downloaded? Then read the saved copy and stop here.
    if path.exists():
        return path.read_bytes()

    # Not saved yet: download it.
    # timeout=30 means "give up if the server doesn't answer within 30 s",
    # otherwise a dead server could make the program wait forever.
    response = requests.get(url, headers=HEADERS, timeout=30)

    # Wait BEFORE checking for errors, so we are polite even when a
    # request fails and we move straight on to the next one.
    time.sleep(DELAY_SECONDS)

    # If the status code is an error (404 not found, 403 forbidden,
    # 500 server error...), stop here with an exception. Without this line
    # we would save the site's error page as if it were a tale.
    response.raise_for_status()

    # Save an exact copy of what the server sent. .content is the raw bytes;
    # writing bytes means nothing is changed or re-encoded on the way.
    path.parent.mkdir(parents=True, exist_ok=True)  # make the folder if needed
    path.write_bytes(response.content)
    return response.content


# ---------------------------------------------------------------------------
# Naming files
# ---------------------------------------------------------------------------

def slug_from_url(url):
    """Return the last part of a URL, e.g. '.../book/x/the-creation' -> 'the-creation'.

    Step by step, for 'https://site.com/book/x/the-creation/':
      .split("#")[0]      drop any '#fragment' at the end
      .split("?")[0]      drop any '?query=...' at the end
      .rstrip("/")        drop a trailing slash -> '.../the-creation'
      .rsplit("/", 1)     split once, at the LAST slash
                          -> ['https://site.com/book/x', 'the-creation']
      [-1]                keep the last piece -> 'the-creation'

    Some sites end their addresses in '.html' ('.../Arab_folktale_35.html').
    That ending is removed too, because page_path() adds '.html' itself and
    we don't want 'Arab_folktale_35.html.html'.
    """
    url = url.split("#")[0].split("?")[0]
    slug = url.rstrip("/").rsplit("/", 1)[-1]
    return slug.removesuffix(".html").removesuffix(".htm")


def page_path(folder, num, url):
    """Return where the page for one row is saved, e.g. folder/05_the-creation.html.

    The number in front keeps the files sorted in book order.
    Both downloading and, later, text extraction call this function, so the
    two can never disagree about a file's name. If you change the naming
    scheme, you change it here only.
    """
    return Path(folder) / f"{num}_{slug_from_url(url)}.html"


# ---------------------------------------------------------------------------
# Downloading many pages
# ---------------------------------------------------------------------------

def download_pages(df, folder):
    """Download the page for every row of `df` into `folder`.

    `df` must be a pandas DataFrame with these columns:
      - url : the page to download
      - num : the chapter number, used at the start of the file name

    Pages already saved are skipped (fetch() reads them from disk), so if
    the run stops halfway you can simply run it again.

    One page failing does not stop the others. Failures are collected and
    returned as a list of (url, error message) pairs, so you can look at them
    afterwards. An empty list means everything worked.

    To test on a few pages first, pass only part of the table:
        download_pages(df.head(3), folder)
    """
    failed = []

    # itertuples() goes through the table one row at a time.
    # Each row's columns can be read as row.url, row.num, ...
    for row in df.itertuples():
        path = page_path(folder, row.num, row.url)
        already_saved = path.exists()

        try:
            fetch(row.url, path)
        except requests.RequestException as error:
            # RequestException covers every problem requests can have:
            # no connection, timeout, error status code...
            failed.append((row.url, str(error)))
            print(f"FAILED  {row.url}  ({error})")
            continue  # skip the rest of this loop and go to the next row

        # A short progress line, since downloading takes a while.
        # (The results themselves are returned, not printed.)
        status = "saved already" if already_saved else "downloaded"
        print(f"{status:14}  {path.name}")

    return failed
