"""Run the pinned WeNet WER scorer with unnamed Unicode handled as Other."""

from pathlib import Path
import runpy
import sys
import unicodedata


def main():
    scorer = (
        Path(__file__).resolve().parents[1]
        / "upstream-sagalee" / "wenet" / "tools" / "compute-wer.py"
    )
    original_name = unicodedata.name

    def name_with_default(character, default=""):
        return original_name(character, default)

    # WeNet uses Unicode names to label word clusters. Its fallback for an
    # unrecognized name is Other, and the words still reach the edit-distance scorer.
    unicodedata.name = name_with_default
    sys.argv[0] = str(scorer)
    try:
        runpy.run_path(str(scorer), run_name="__main__")
    finally:
        unicodedata.name = original_name


if __name__ == "__main__":
    main()
