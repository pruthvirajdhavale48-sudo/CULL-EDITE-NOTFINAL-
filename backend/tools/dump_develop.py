#!/usr/bin/env python3
"""Read-only dump of how Lightroom stored develop settings for a photo.

Use it to capture the EXACT profile/Look format Lightroom writes when you apply a
preset by hand, so CullAndEdit can match it byte-for-byte.

Usage:
    python3 backend/tools/dump_develop.py "/path/to/catalog.lrcat" TJSD6005

    - 1st arg: path to the .lrcat (opened READ-ONLY, never modified)
    - 2nd arg (optional): a photo's base filename (no extension). If omitted, the
      first photo that has develop adjustments + a Look is dumped.

Nothing is written. Copy the printed block back to the assistant.
"""
import sqlite3
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    lrcat = Path(sys.argv[1])
    want = sys.argv[2] if len(sys.argv) > 2 else None
    if not lrcat.is_file():
        print(f"Not found: {lrcat}")
        return 2

    con = sqlite3.connect(f"file:{lrcat.as_posix()}?immutable=1&mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if want:
            rows = con.execute(
                """
                SELECT lf.baseName AS name, ids.text AS text
                FROM AgLibraryFile lf
                JOIN Adobe_images ai ON ai.rootFile = lf.id_local
                JOIN Adobe_imageDevelopSettings ids ON ids.image = ai.id_local
                WHERE lower(lf.baseName) = lower(?) AND ids.text IS NOT NULL
                LIMIT 1
                """, (want,)).fetchall()
        else:
            rows = con.execute(
                """
                SELECT lf.baseName AS name, ids.text AS text
                FROM Adobe_imageDevelopSettings ids
                JOIN Adobe_images ai ON ai.id_local = ids.image
                JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile
                WHERE ids.hasDevelopAdjustments = 1 AND ids.text LIKE '%Look%'
                LIMIT 1
                """).fetchall()
    except sqlite3.Error as e:
        print(f"Query failed (schema?): {e}")
        return 1
    finally:
        con.close()

    if not rows:
        print("No matching photo with develop settings found.")
        return 1

    for r in rows:
        print(f"===== {r['name']} — Adobe_imageDevelopSettings.text =====")
        print(r["text"])
        print("===== end develop text =====\n")

    # Also dump the History steps for that photo so we can see how Lightroom
    # stores a hand-applied preset step (name vs text vs valueString columns).
    con = sqlite3.connect(f"file:{lrcat.as_posix()}?immutable=1&mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        steps = con.execute(
            """
            SELECT h.name AS name, h.valueString AS valueString,
                   h.relValueString AS relValueString,
                   substr(h.text,1,60) AS text_head, length(h.text) AS text_len
            FROM Adobe_libraryImageDevelopHistoryStep h
            JOIN Adobe_images ai ON ai.id_local = h.image
            JOIN AgLibraryFile lf ON lf.id_local = ai.rootFile
            WHERE lower(lf.baseName) = lower(?)
            ORDER BY h.dateCreated
            """, (want or rows[0]["name"],)).fetchall()
    except sqlite3.Error as e:
        print(f"(history query failed: {e})")
        steps = []
    finally:
        con.close()

    print("===== History steps (name | valueString | relValueString | text[:60]) =====")
    for s in steps:
        print(f"  name={s['name']!r}  valueString={s['valueString']!r}  "
              f"relValueString={s['relValueString']!r}  text_len={s['text_len']}  "
              f"text_head={s['text_head']!r}")
    print("===== end history =====")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
