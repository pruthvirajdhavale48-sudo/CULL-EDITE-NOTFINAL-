"""Normalise camera metadata into a stable identity, for every make and generation.

WHY. Camera identity reaches us as whatever string the body, the converter or the
photographer's catalogue happened to write. The same camera appears as `SONY ILCE-7M4`,
`Sony A7 IV`, `α7 IV` and bare `ILCE-7M4`; a Canon body as `Canon EOS R6m2` or
`Canon EOS R6 Mark II`. Exact string matching therefore fails silently and, worse, fails
ASYMMETRICALLY: a per-model lookup hits on one spelling and misses on another, so the same
photograph gets a different answer depending on which tool wrote its metadata.

This module resolves all of those to one identity:

    manufacturer  canonical maker key            "sony"
    model         canonical model name           "ILCE-7M4"
    family        body line, generation removed  "sony-alpha-7"
    generation    integer where the name says    4
    sensor_type   only where it is known         "full_frame"
    raw_format    from the file extension        "arw"
    lens_make / lens_model                       passed through

It is deliberately a NORMALISER, not a database of corrections. Nothing here decides any
white balance; it only ensures that whatever a later layer knows about a camera is found
regardless of how the name was spelled. A body it has never seen still resolves — it keeps
its own model string and reports the family it can infer — so new and future models work
without an entry being added here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

# Roman numerals as camera names use them (Mark II, A7 IV). Small and closed on purpose:
# no camera line has ever reached XX, and a general parser would start matching words.
_ROMAN: Dict[str, int] = {
    "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8,
    "ix": 9, "x": 10, "xi": 11, "xii": 12,
}

# Marketing name -> the model string the body itself writes into EXIF. Only aliases that
# genuinely differ from the EXIF name need to be here; every other spelling is handled by
# the general normalisation below, so this stays short rather than becoming a model table.
_ALIASES: Dict[str, str] = {
    # Sony writes ILCE-*; the world says A7/alpha.
    "a7": "ILCE-7", "a7m2": "ILCE-7M2", "a7m3": "ILCE-7M3", "a7m4": "ILCE-7M4",
    "a7m5": "ILCE-7M5",
    "a7r": "ILCE-7R", "a7rm2": "ILCE-7RM2", "a7rm3": "ILCE-7RM3", "a7rm4": "ILCE-7RM4",
    "a7rm5": "ILCE-7RM5",
    "a7s": "ILCE-7S", "a7sm2": "ILCE-7SM2", "a7sm3": "ILCE-7SM3",
    "a7c": "ILCE-7C", "a7cm2": "ILCE-7CM2",
    "a9": "ILCE-9", "a9m2": "ILCE-9M2", "a9m3": "ILCE-9M3",
    "a1": "ILCE-1", "a1m2": "ILCE-1M2",
    "a6400": "ILCE-6400", "a6600": "ILCE-6600", "a6700": "ILCE-6700",
}

_MAKER_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("canon", ("canon",)),
    ("sony", ("sony", "ilce", "dsc-", "slt-", "nex-", "a7", "a9", "a1")),
    ("nikon", ("nikon", "nikkor")),
    ("fujifilm", ("fujifilm", "fuji", "x-", "gfx")),
    ("panasonic", ("panasonic", "lumix", "dmc-", "dc-")),
    ("olympus", ("olympus", "om digital", "om system", "om-", "e-m", "pen-")),
    ("leica", ("leica",)),
    ("hasselblad", ("hasselblad",)),
    ("pentax", ("pentax", "ricoh")),
    ("sigma", ("sigma",)),
    ("phaseone", ("phase one", "phaseone", "iq3", "iq4", "xf ")),
    ("samsung", ("samsung", "nx")),
    ("gopro", ("gopro", "hero", "dji", "insta360")),
)

# Body line -> sensor size, only where the whole line shares one. Lines that mix formats
# are deliberately absent: an unknown sensor is reported as None, never guessed.
_SENSOR_BY_FAMILY: Dict[str, str] = {
    "sony-alpha-7": "full_frame", "sony-alpha-9": "full_frame",
    "sony-alpha-1": "full_frame", "canon-eos-r": "full_frame",
    "nikon-z": "full_frame", "fujifilm-gfx": "medium_format",
    "hasselblad-x": "medium_format", "phaseone-iq": "medium_format",
    "fujifilm-x": "aps_c", "olympus-om": "micro_four_thirds",
    "panasonic-lumix-g": "micro_four_thirds",
}

_RAW_EXT = {
    "cr2": "cr2", "cr3": "cr3", "crw": "crw", "arw": "arw", "sr2": "sr2", "srf": "srf",
    "nef": "nef", "nrw": "nrw", "raf": "raf", "rw2": "rw2", "orf": "orf", "ori": "ori",
    "pef": "pef", "dng": "dng", "x3f": "x3f", "iiq": "iiq", "3fr": "3fr", "fff": "fff",
    "srw": "srw", "gpr": "gpr", "rwl": "rwl", "mrw": "mrw", "erf": "erf", "kdc": "kdc",
    "jpg": "jpeg", "jpeg": "jpeg", "heic": "heic", "heif": "heif", "tif": "tiff",
    "tiff": "tiff", "png": "png",
}


@dataclass(frozen=True)
class CameraIdentity:
    """One camera, however its name was spelled. Every field may be None."""

    manufacturer: Optional[str] = None
    model: Optional[str] = None
    raw_model: Optional[str] = None
    family: Optional[str] = None
    generation: Optional[int] = None
    sensor_type: Optional[str] = None
    raw_format: Optional[str] = None
    lens_make: Optional[str] = None
    lens_model: Optional[str] = None

    @property
    def key(self) -> str:
        """Stable lookup key: canonical model when known, else family, else 'unknown'."""
        return self.model or self.family or "unknown"


def _strip_maker(text: str, maker: Optional[str]) -> str:
    """Drop the maker's own name and its corporate suffixes from a model string."""
    s = text
    for word in ("corporation", "imaging company", "camera ag", "digital solutions",
                 "optical co., ltd.", "co., ltd.", "imaging", "cameras"):
        s = s.replace(word, " ")
    if maker:
        for word in (maker, "om system", "phase one", "hasselblad", "fujifilm", "panasonic",
                     "olympus", "pentax", "ricoh", "samsung", "leica", "sigma", "nikon",
                     "canon", "sony", "gopro"):
            s = re.sub(r"\b%s\b" % re.escape(word), " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _roman_to_arabic(text: str) -> str:
    """`R6 Mark II` -> `R6 Mark 2`, `A7 IV` -> `A7 4`, so both spellings collapse.

    Two or more characters only. A single `X`, `I` or `V` is far more often part of a model
    code than a numeral: matching them turned Fujifilm's `X-T50` into `10-T50` and would do
    the same to Hasselblad's X-system and Leica's V-Lux.
    """
    def sub(m: "re.Match[str]") -> str:
        return str(_ROMAN[m.group(0).lower()])
    return re.sub(r"\b(?:ii|iii|iv|vi|vii|viii|ix|xi|xii)\b", sub, text, flags=re.I)


def manufacturer_of(make: Optional[str], model: Optional[str]) -> Optional[str]:
    """Canonical maker key from EXIF Make when present, else inferred from the model."""
    for src in (make, model):
        if not src:
            continue
        # Fold the marketing spellings before matching, or a bare "α7 IV" (no Make tag)
        # resolves its model correctly while reporting no manufacturer at all.
        s = str(src).strip().lower().replace("α", "a").replace("alpha", "a")
        for maker, prefixes in _MAKER_PATTERNS:
            for pre in prefixes:
                if s.startswith(pre) or (" " + pre) in s:
                    return maker
    return None


def _canonical_model(maker: Optional[str], model: str) -> str:
    """Resolve marketing spellings to the model string the body writes into EXIF."""
    s = _strip_maker(model.strip().lower(), maker)
    # "a7iv" written without a space still has to read as a numeral, so give the roman
    # token the word boundary its match needs.
    s = re.sub(r"(\d)(ii|iii|iv|vi|vii|viii|ix|xi|xii)\b", r"\1 \2", s)
    # A TRAILING single numeral is a real generation marker ("A7R V", "Mark V"), but only
    # when a model number already precedes it. That proviso is what keeps a bare model
    # letter -- Leica's X, Hasselblad's X -- from being read as ten.
    if re.search(r"\d", s):
        s = re.sub(r"(?<=\s)(i|v|x)$", lambda m: str(_ROMAN[m.group(0).lower()]), s, flags=re.I)
    s = _roman_to_arabic(s)
    # `a7 4` / `a7-iv` / `alpha 7 iv` -> `a7m4`; `r6 mark 2` -> `r6m2`.
    s = s.replace("α", "a").replace("alpha", "a")
    s = re.sub(r"\ba\s+(\d)", r"a\1", s)          # "alpha 7 4" -> "a7 4"
    s = re.sub(r"\bmark\s*(\d+)", r"m\1", s)
    s = re.sub(r"(\d)\s+m(\d)", r"\1m\2", s)      # "r6 m2" -> "r6m2"
    s = re.sub(r"^(a\d+[a-z]?)[\s-]+(\d+)$", r"\1m\2", s)
    s = re.sub(r"^(eos\s*)?(r\d+)[\s-]+(\d+)$", r"\2m\3", s)
    key = re.sub(r"[\s-]+", "", s)
    if key in _ALIASES:
        return _ALIASES[key]
    # Sony's marketing names follow one rule, so derive it rather than listing every body:
    # a7m4 -> ILCE-7M4, a7rm5 -> ILCE-7RM5, a9m3 -> ILCE-9M3. This is what lets a model
    # announced after today ("A7 VI") normalise without an entry being added here.
    if maker == "sony":
        m = re.fullmatch(r"a(\d+)([rsc]?)(?:m(\d+))?", key)
        if m:
            return "ILCE-%s%s%s" % (m.group(1), m.group(2).upper(),
                                    ("M" + m.group(3)) if m.group(3) else "")
    # Canon spells one body two ways ("R6m2" and "R6 Mark II"); rebuild the EXIF form so
    # both spellings produce the same lookup key rather than merely the same family.
    if maker == "canon":
        # Searched on the spaced form: the space-stripped key ("eosr6m2") has no word
        # boundary before the R, so the match silently never fired.
        m = re.search(r"\br(\d+)(?:m(\d+))?\b", s)
        if m:
            return "Canon EOS R%s%s" % (m.group(1),
                                        ("m" + m.group(2)) if m.group(2) else "")
    return model.strip()


def _family_and_generation(maker: Optional[str], model: str) -> Tuple[Optional[str], Optional[int]]:
    """Body line with the generation removed, plus that generation as an integer."""
    s = _roman_to_arabic(_strip_maker(model.strip().lower(), maker))
    s = re.sub(r"\bmark\s*(\d+)", r"m\1", s)
    gen: Optional[int] = None

    if maker == "sony":
        # ILCE-7RM5 -> line "7R", generation 5. The generation suffix is `M<n>`, so the
        # line letters must not swallow that trailing M (which produced "sony-alpha-7-rm").
        m = re.match(r"ilce-(\d+)([a-z]*?)(?:m(\d+))?$", s.replace(" ", ""))
        if m:
            suffix = m.group(2) or ""
            gen = int(m.group(3)) if m.group(3) else 1
            return "sony-alpha-%s%s" % (m.group(1), ("-" + suffix) if suffix else ""), gen
        return "sony", None
    if maker == "canon":
        s = re.sub(r"(\d)\s+m(\d)", r"\1m\2", s)      # "r6 m2" -> "r6m2"
        m = re.search(r"\br(\d+)m(\d+)|\br(\d+)\b", s)
        if m and (m.group(1) or m.group(3)):
            return "canon-eos-r", int(m.group(2)) if m.group(2) else 1
        m = re.search(r"\br(\d+)m?(\d*)", s)
        if m:
            return "canon-eos-r", int(m.group(2)) if m.group(2) else 1
        m = re.search(r"(\d+)d\b", s)
        if m:
            return "canon-eos-dslr", None
        return "canon-eos", None
    if maker == "nikon":
        if re.search(r"\bz\s*\d", s):
            return "nikon-z", None
        if re.search(r"\bd\d", s):
            return "nikon-dslr", None
        return "nikon", None
    if maker == "fujifilm":
        if "gfx" in s:
            return "fujifilm-gfx", None
        if s.startswith("x") or " x" in s:
            return "fujifilm-x", None
        return "fujifilm", None
    if maker == "panasonic":
        if re.search(r"\b(dc|dmc)-?g", s) or s.startswith("g"):
            return "panasonic-lumix-g", None
        if re.search(r"\b(dc|dmc)-?s", s) or s.startswith("s"):
            return "panasonic-lumix-s", None
        return "panasonic-lumix", None
    if maker == "olympus":
        return "olympus-om", None
    if maker == "hasselblad":
        return "hasselblad-x" if s.strip().startswith("x") else "hasselblad", None
    if maker == "phaseone":
        return "phaseone-iq" if "iq" in s else "phaseone", None
    if maker:
        return maker, None
    return None, None


def identify(make: Optional[str] = None, model: Optional[str] = None,
             path: Optional[str] = None, lens_make: Optional[str] = None,
             lens_model: Optional[str] = None) -> CameraIdentity:
    """Normalise whatever camera metadata we have into one identity.

    Every argument is optional and any of them may be missing or unrecognised; the result
    simply carries None for what could not be determined. A body this module has never
    seen keeps its own model string, so future cameras resolve without a code change.
    """
    maker = manufacturer_of(make, model)
    canonical = _canonical_model(maker, model) if model else None
    # Derived from the CANONICAL name: "A7 IV" and "ILCE-7M4" must agree on family and
    # generation, not merely on the model string.
    family, generation = (_family_and_generation(maker, canonical) if canonical
                          else (None, None))
    if family is None and maker:
        family = maker

    raw_format = None
    if path:
        ext = str(path).rsplit(".", 1)[-1].lower() if "." in str(path) else ""
        raw_format = _RAW_EXT.get(ext)

    return CameraIdentity(
        manufacturer=maker,
        model=canonical,
        raw_model=model,
        family=family,
        generation=generation,
        sensor_type=_SENSOR_BY_FAMILY.get(family or ""),
        raw_format=raw_format,
        lens_make=lens_make,
        lens_model=lens_model,
    )
