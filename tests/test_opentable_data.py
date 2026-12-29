"""Verify the bundled OpenTable variant against the original file."""

import csv


def test_opentable2_retains_last_rows_in_original_order(source_root):
    """Keep the last complete record per user and restaurant, including its position."""
    def records(name):
        path = source_root / "dataset" / name / (name + ".inter")
        with path.open(encoding="ascii", newline="") as stream:
            rows = csv.reader(stream)
            return next(rows), list(rows)

    header, original = records("opentable")
    other_header, cleaned = records("opentable2")
    assert header == other_header
    assert len(original) == 19537
    seen = set()
    kept = []
    for row in reversed(original):
        assert len(row) == len(header) == 7
        pair = tuple(row[:2])
        if pair not in seen:
            seen.add(pair)
            kept.append(row)
    assert len(cleaned) == len(seen) == 6366
    assert cleaned == kept[::-1]
    assert len({row[0] for row in cleaned}) == 1309
    assert len({row[1] for row in cleaned}) == 91
