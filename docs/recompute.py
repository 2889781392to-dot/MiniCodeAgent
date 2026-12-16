"""Recompute the published aggregates using only the standard library."""
import csv
from pathlib import Path

with Path(__file__).with_name("cohorts.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))

arms = {(r["cohort"], r["arm"]): r for r in rows}
if len(arms) != len(rows):
    raise ValueError("Duplicate cohort arm")
for row in rows:
    if sum(int(row[k]) for k in ("passed", "failed", "missing")) != int(row["runs"]):
        raise ValueError(f"Inconsistent denominator in {row['cohort']}")


def total(field):
    return sum(int(row[field]) for row in rows)


def compare(cohort, field, before, after):
    a, b = (arms[cohort, arm] for arm in (before, after))
    if a["runs"] != b["runs"]:
        raise ValueError("Unequal planned denominators")
    old, new = int(a[field]), int(b[field])
    print(f"{cohort} {field}: {old:,} -> {new:,} ({(new - old) / old:+.1%})")


print(f"{total('runs')} runs, {total('requests'):,} requests")
print(f"{total('input_tokens'):,} input + {total('output_tokens'):,} output"
      f" = {total('input_tokens') + total('output_tokens'):,} tokens")
compare("budget", "length_stops", "B", "C")
compare("validation", "requests", "A", "B")
compare("validation", "input_tokens", "A", "B")
compare("validation", "output_tokens", "A", "B")
