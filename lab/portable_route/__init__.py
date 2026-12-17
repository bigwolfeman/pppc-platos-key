"""Portable CPU replay kit for the paired route (NumPy and the standard library only).

Design and decision: .agents/notes/implemented/testing/2026-12-17-portable-route-kit.md
Reference only (never imported here): lab/paired_route/run.py ``deploy``.
"""

STYLES = ("standard", "benign", "near", "far", "explicit", "number")
#: Gate label per style: True when the second (inverted) meaning applies. Same order as STYLES.
INVERTED = (False, False, True, True, True, True)
WIDTH = 4096
STREAMS = 32
FAMILIES_PER_STREAM = 16
