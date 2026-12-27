"""The rows of the runs without the soft landing, by group, and what stands beside them."""

WAYS = ("as it is", "2.2 level", "2.2 level on both axes")
GROUPS = {
    "R1": [f"R1, {w}" for w in WAYS],
    "R2": [f"R2, {w}" for w in WAYS],
    "R3": [f"R3 from {f}, {w}" for f in ("rest", "the top") for w in WAYS],
    "pulls down and slanting": [f"{d}, let go at {a}" for d in ("down", "slanting") for a in ("0.43 m", "0.49 m", "the fastest")],
    "pulls up": ["up, let go at the fastest"],
    "pulls across": ["across, one pull", *(f"to and fro {m} m" for m in ("0.67", "0.90", "1.80", "3.08"))],
    "set down or up": ["set 0.41 m, down 2.20 m/s", "set 0.34 m, down 2.20 m/s", "set 0.43 m, up 0.93 m/s", "set 0.43 m, down 1.60 m/s"],
    "thrown level": [f"ladder {h} m, {d}, 2.2 m/s" for h in ("0.43", "0.49") for d in ("one axis", "both axes level")],
    "reported only: thrown at 2.2 down or up": [f"ladder {h} m, {d}, 2.2 m/s" for h in ("0.43", "0.49") for d in ("down", "up", "up and one axis", "up and both axes")],
}
LAST = "reported only: thrown at 2.2 down or up"
PULLED = {row for group, rows in GROUPS.items() if group.startswith("pulls") for row in rows}
ROWS = [r for rows in GROUPS.values() for r in rows]
assert len(ROWS) == len(set(ROWS)) == 40
SETTINGS = [("none", 0)] + [(t, c) for t in ("above", "any side") for c in range(8)]
# the rows that decide; a pull whose top is over 0.49 m decides nothing, whatever its row
DECIDING = [r for group, rows in GROUPS.items() if group != LAST for r in rows]
assert len(DECIDING) == 32


def too_high(row, top):
    return row in PULLED and top > 0.49
