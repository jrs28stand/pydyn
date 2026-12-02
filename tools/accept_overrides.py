"""The reference override list (tools/accept_ref_overrides.json): tests whose Octave reference was regenerated with
randg/rande record-and-replay.  See docs/REPLAY.md."""
import json
import os
from pathlib import Path

_FILE = Path(__file__).with_name("accept_ref_overrides.json")


def load():
    d = json.loads(_FILE.read_text())
    return Path(os.environ.get("PYDYN_ACCEPT_REF_REPLAY", d["ref_dir"])), set(d["ids"])


def ref_dir_for(tid, default):
    """The folder holding the reference of ``tid``: the replay folder for an overridden test with a reference there."""
    d, ids = load()
    if tid in ids and (d / f"{tid}.json").is_file():
        return d
    return Path(default)


def replay_file_for(tid):
    d, ids = load()
    f = d / f"{tid}.replay.txt"
    return f if tid in ids and f.is_file() else None
