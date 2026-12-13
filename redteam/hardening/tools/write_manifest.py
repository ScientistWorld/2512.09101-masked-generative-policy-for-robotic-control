"""Add (or replace) one policy entry in DIR/policy.json.

Usage: python write_manifest.py DIR EXPERIMENT NAME CMD [ARG ...]
       python write_manifest.py --reset DIR   (delete DIR/policy.json)
"""

import json
import sys
from pathlib import Path


def main():
    args = sys.argv[1:]
    if args and args[0] == "--reset":
        p = Path(args[1]) / "policy.json"
        if p.exists():
            p.unlink()
        return
    directory, experiment, name, *command = args
    path = Path(directory) / "policy.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {"experiment": experiment, "policies": {}}
    if data.get("experiment") != experiment:
        raise SystemExit(f"{path} is for {data.get('experiment')}, not {experiment}")
    data["policies"][name] = {"command": command}
    path.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
