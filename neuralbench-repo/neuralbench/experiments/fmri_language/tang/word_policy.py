"""Word inventories used for Tang's initial hypotheses and repetition filter."""

from pathlib import Path
from zipfile import ZipFile
from zlib import crc32

# The published decoder proposes these six pronouns in this order on its first step.
OPENING_WORDS = ("i", "we", "she", "he", "they", "it")
STOPWORDS_ARCHIVE = "nltk-stopwords-2022-07-04.zip"


def _historical_inventory(words):
    """Identify the 179-word English corpus independently of its storage order."""
    inventory = frozenset(words)
    canonical = "\n".join(sorted(inventory)).encode("utf-8")
    return inventory if len(inventory) == 179 and crc32(canonical) == 1352821980 else None


def load_stopwords(asset_root: str | Path) -> frozenset[str]:
    """Load the NLTK English stopwords used by the Tang decoder.

    Parameters
    ----------
    asset_root : str or pathlib.Path
        Tang data directory. A matching local NLTK corpus also works when the
        historical archive has not been downloaded into this directory.

    Returns
    -------
    frozenset of str
        The 179 words exempt from unigram repetition filtering.
    """
    archive = Path(asset_root) / "archives" / STOPWORDS_ARCHIVE
    if archive.is_file():
        with ZipFile(archive) as bundle:
            words = bundle.read("stopwords/english").decode("utf-8").splitlines()
        inventory = _historical_inventory(words)
        if inventory is None:
            raise ValueError(f"Expected the historical English stopwords in {archive}")
        return inventory

    try:
        from nltk.corpus import stopwords

        inventory = _historical_inventory(stopwords.words("english"))
    except (ImportError, LookupError):
        inventory = None
    if inventory is None:
        raise FileNotFoundError(
            f"Missing Tang's 179-word NLTK English corpus. Run acquire_stopwords({str(asset_root)!r}) "
            "from neuralbench.experiments.fmri_language.tang.assets."
        )
    return inventory
