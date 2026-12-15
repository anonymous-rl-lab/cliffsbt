#!/usr/bin/env python3
"""Natural-prior four-protein acquisition replay. Help/check never train; pass --run explicitly."""
from __future__ import annotations


def main(argv=None):
    from pathlib import Path
    import sys
    entry_dir = Path(__file__).resolve().parent
    if str(entry_dir) not in sys.path:
        sys.path.insert(0, str(entry_dir))
    from _entrypoint import dispatch
    return dispatch("protein_natural_replay", argv)


if __name__ == "__main__":
    raise SystemExit(main())
