"""Append-only run log: one entry per executed run, in logs/RUN_LOG.md.

Why this exists separately from STATUS.md. STATUS is the project narrative — what
was decided and why. RUN_LOG is the execution record — what command produced which
number, on which inputs, for how long. Months later the question is usually "where
did 5.9724 come from and can I reproduce it", and that needs the command, the config,
the checkpoint, and the data version, not the narrative.

Entries are append-only and never edited. If a run is superseded, a later entry says
so; the earlier one stays.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[2]
LOG = REPO / "logs" / "RUN_LOG.md"

HEADER = """# RUN LOG

Append-only execution record. One entry per run. **Never edit an entry** — if a run
is superseded, a later entry says so and the earlier one stays, so a number can
always be traced to the run that produced it.

`STATUS.md` is the narrative (what was decided, and why). This is the ledger (what
was executed, on what, and what came out).

Fields: **when** (UTC) · **cmd** what to re-run · **inputs** data/checkpoint the
result depends on · **result** the headline numbers · **artifacts** files written ·
**notes** caveats that change how the result should be read.

---
"""


def _now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def append(name: str, cmd: str, inputs: dict, result: dict,
           artifacts: list | None = None, notes: str = "",
           duration: str = "", status: str = "ok") -> None:
    """Append one run entry. Safe to call from any stage."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if not LOG.exists():
        LOG.write_text(HEADER)
    badge = {"ok": "", "failed": " — **FAILED**", "superseded": " — *superseded*"}.get(status, "")
    lines = [f"\n## {name}{badge}", "",
             f"- **when** {_now()}" + (f" · **duration** {duration}" if duration else ""),
             f"- **cmd** `{cmd}`"]
    if inputs:
        lines.append("- **inputs**")
        for k, v in inputs.items():
            lines.append(f"    - {k}: `{v}`")
    if result:
        lines.append("- **result**")
        for k, v in result.items():
            v = f"{v:,.4f}" if isinstance(v, float) else (f"{v:,}" if isinstance(v, int) else v)
            lines.append(f"    - {k}: **{v}**")
    if artifacts:
        lines.append("- **artifacts** " + ", ".join(f"`{a}`" for a in artifacts))
    if notes:
        lines.append(f"- **notes** {notes}")
    with open(LOG, "a") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cmd", default="")
    ap.add_argument("--inputs", default="{}")
    ap.add_argument("--result", default="{}")
    ap.add_argument("--artifacts", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--duration", default="")
    ap.add_argument("--status", default="ok")
    a = ap.parse_args()
    append(a.name, a.cmd, json.loads(a.inputs), json.loads(a.result),
           [x for x in a.artifacts.split(",") if x], a.notes, a.duration, a.status)
    print(f"appended: {a.name}")
