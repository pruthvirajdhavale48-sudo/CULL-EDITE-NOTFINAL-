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

    Event path is Root|Event|<Event>|<Composite> — the composite hangs UNDER its parent
    event rather than replacing it, so "all haldi" and "bride haldi only" are both one
    click in Lightroom's keyword tree.
    """
    paths: List[List[str]] = []

    event = getattr(labels, "event", UNSORTED) or UNSORTED
    if event == UNSORTED:
        paths.append([ROOT, EVENT_BRANCH, _pretty(UNSORTED)])
    else:
        path = [ROOT, EVENT_BRANCH, _pretty(event, taxonomy, "event")]
        composite = getattr(labels, "composite", None)
        if composite:
            path.append(_pretty(composite, taxonomy, "event"))
        paths.append(path)

    subject = getattr(labels, "subject", UNSORTED) or UNSORTED
    paths.append([ROOT, SUBJECT_BRANCH,
                  _pretty(subject, taxonomy, "subject") if subject != UNSORTED
                  else _pretty(UNSORTED)])

    # A blank level would render as an unnamed, unselectable folder in Lightroom.
    return [[lvl for lvl in p if str(lvl).strip()] for p in paths if p]


def flat_terms(labels, taxonomy=None) -> List[str]:
    """dc:subject leaves, order-stable and deduplicated."""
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
