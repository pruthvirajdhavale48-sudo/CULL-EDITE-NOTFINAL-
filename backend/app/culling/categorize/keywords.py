# app/culling/categorize/keywords.py
"""Turn a frame's labels into Lightroom keyword XML.

TWO CHANNELS, BOTH REQUIRED. Lightroom builds its keyword TREE from
`lr:hierarchicalSubject` ("CullAndEdit|Event|Haldi|Bride Haldi"), but its keyword SEARCH
and most other tools read the flat `dc:subject`. Writing only the hierarchy gives a tree
that filters badly elsewhere; writing only the flat list gives no tree at all. So both are
emitted from the same labels, and the flat list is the hierarchy's leaves.

NO EMPTY NODES. "unsorted" is a real label and is emitted as one — it is how the
photographer finds the frames the system would not commit to. But a node is never emitted
empty, and a hierarchy is never emitted with a blank level, because Lightroom renders a
blank level as an unnamed folder that cannot be selected or deleted.

This module builds STRINGS only. The single sidecar write stays where it always was.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

ROOT = "CullAndEdit"
EVENT_BRANCH = "Event"
SUBJECT_BRANCH = "Subject"
UNSORTED = "unsorted"


class _DictLabel:
    """A persisted label dict, read with the same attribute access as a live Label."""
    __slots__ = ("key", "name", "confidence", "axis", "source", "uncertain")

    def __init__(self, d: dict):
        self.key = d.get("key", "")
        self.name = d.get("name", "")
        self.confidence = float(d.get("confidence", 0.0))
        self.axis = d.get("axis", "subject")
        self.source = d.get("source", "auto")
        self.uncertain = bool(d.get("uncertain", False))


def _esc(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _pretty(key: str, taxonomy=None, axis: str = "event") -> str:
    """Human label for a key. The taxonomy owns the wording; the fallback is only for
    composite leaves, which are defined by their parent's `principal_split`."""
    if taxonomy is not None:
        table = taxonomy.event if axis == "event" else taxonomy.subject
        cat = table.get(key)
        if cat is not None:
            return cat.label
    return str(key).replace("_", " ").title()


def hierarchy_for(labels, taxonomy=None) -> List[List[str]]:
    """The hierarchical paths for one frame, as lists of level names.

    MULTI-LABEL: a frame emits one path per label it earned, so a bride at her haldi
    lands in the Haldi tree, the Bride tree and the Portrait tree at once. The event
    path nests the scene under its event — Root|Event|Haldi|Bride Haldi — so "all
    haldi" and "bride haldi only" are each one click in Lightroom's keyword tree.
    """
    # Accepts either a live FrameClassification or the plain dict persisted on the
    # Frame — delivery runs in a later process and only ever has the dict.
    if isinstance(labels, dict):
        cats = [_DictLabel(c) for c in (labels.get("categories") or [])]
        event_key = labels.get("event")
    else:
        cats = list(getattr(labels, "categories", None) or [])
        event_key = getattr(labels, "event", None)

    paths: List[List[str]] = []

    if not cats:
        return [[ROOT, EVENT_BRANCH, _pretty(UNSORTED)]]

    event_name = _pretty(event_key, taxonomy, "event") if event_key else None

    for l in cats:
        axis = getattr(l, "axis", "subject")
        name = getattr(l, "name", None) or _pretty(getattr(l, "key", ""))
        if axis == "event":
            paths.append([ROOT, EVENT_BRANCH, name])
        elif axis == "scene":
            # A scene hangs UNDER its event, never instead of it.
            paths.append([ROOT, EVENT_BRANCH, event_name, name] if event_name
                         else [ROOT, EVENT_BRANCH, name])
        else:
            paths.append([ROOT, SUBJECT_BRANCH, name])

    # Drop blank levels: Lightroom renders one as an unnamed, unselectable folder.
    cleaned = [[lvl for lvl in p if str(lvl).strip()] for p in paths]
    # Dedup, order-stable.
    seen, out = set(), []
    for p in cleaned:
        t = tuple(p)
        if p and t not in seen:
            seen.add(t); out.append(p)
    return out


def flat_terms(labels, taxonomy=None) -> List[str]:
    """dc:subject leaves, order-stable and deduplicated. EVERY label, not just one —
    Lightroom's keyword search reads this list, and a photographer looking for
    "Portrait" must find a bride-haldi portrait through it."""
    seen: List[str] = []
    for path in hierarchy_for(labels, taxonomy):
        leaf = path[-1]
        if leaf not in seen:
            seen.append(leaf)
    return seen


def keyword_elements(labels, taxonomy=None, indent: str = "   ") -> List[str]:
    """The `dc:subject` and `lr:hierarchicalSubject` XML elements for one frame.

    Returns [] when there is nothing to say, so the caller adds no empty node.
    """
    paths = hierarchy_for(labels, taxonomy)
    flat = flat_terms(labels, taxonomy)
    if not paths or not flat:
        return []

    out: List[str] = []
    out.append(f"{indent}<dc:subject>")
    out.append(f"{indent} <rdf:Bag>")
    for term in flat:
        out.append(f"{indent}  <rdf:li>{_esc(term)}</rdf:li>")
    out.append(f"{indent} </rdf:Bag>")
    out.append(f"{indent}</dc:subject>")

    out.append(f"{indent}<lr:hierarchicalSubject>")
    out.append(f"{indent} <rdf:Bag>")
    for path in paths:
        out.append(f"{indent}  <rdf:li>{_esc('|'.join(path))}</rdf:li>")
    out.append(f"{indent} </rdf:Bag>")
    out.append(f"{indent}</lr:hierarchicalSubject>")
    return out
