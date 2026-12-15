#!/usr/bin/env python3
"""LN by k, bounded transfer and rotated HIS7. Help/check never train; pass --run explicitly."""
from __future__ import annotations


def main(argv=None):
    from pathlib import Path
    import sys
    entry_dir = Path(__file__).resolve().parent
    if str(entry_dir) not in sys.path:
        sys.path.insert(0, str(entry_dir))
    from _entrypoint import dispatch
    return dispatch("protein_factorial_transfer_his7", argv)


if __name__ == "__main__":
    raise SystemExit(main())
