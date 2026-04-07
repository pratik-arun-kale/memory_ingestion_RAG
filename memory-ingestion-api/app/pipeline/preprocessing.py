from __future__ import annotations

import re
import logging

import pkg_resources
from symspellpy import SymSpell

log = logging.getLogger(__name__)

_EMOJI_PATTERN = re.compile(
    "[\U00010000-\U0010ffff"
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "]+",
    flags=re.UNICODE,
)


class PreprocessingLayer:
    """
    Text cleaning pipeline:
        1. Strip emojis
        2. Collapse repeated punctuation
        3. Remove non-essential special characters
        4. Collapse whitespace
        5. SymSpell compound spell-correction
    """

    def __init__(self) -> None:
        log.info("loading_symspell_dictionary")
        self._sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        dictionary_path = pkg_resources.resource_filename(
            "symspellpy", "frequency_dictionary_en_82_765.txt"
        )
        self._sym_spell.load_dictionary(dictionary_path, term_index=0, count_index=1)
        log.info("symspell_ready")

    def preprocess(self, text: str) -> str:
        original = text

        # 1. Remove emojis
        text = _EMOJI_PATTERN.sub("", text)

        # 2. Collapse repeated punctuation  !!! → !
        text = re.sub(r"([!?.]){2,}", r"\1", text)

        # 3. Remove chars outside basic writing + punctuation
        text = re.sub(r"[^\w\s.,!?'\"-]", " ", text)

        # 4. Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # 5. Spell correction (compound handles phrases)
        suggestions = self._sym_spell.lookup_compound(text, max_edit_distance=2)
        if suggestions:
            text = suggestions[0].term

        text = text.strip("\"'")

        log.debug(
            "preprocessed",
            extra={"original_preview": original[:60], "clean_preview": text[:60]},
        )
        return text
