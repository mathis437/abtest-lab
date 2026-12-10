from __future__ import annotations

import argparse
import json

from . import data, protocol


def main(argv=None):
    p = argparse.ArgumentParser(prog="abtest")
    s = p.add_subparsers(dest="cmd", required=True)
    s.add_parser("fetch"); s.add_parser("explore"); s.add_parser("freeze"); s.add_parser("reproduce")
    x = s.add_parser("evaluate-confirmatory"); x.add_argument("--allow-repeat", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "fetch":
        print(data.fetch()); return
    df = data.load()
    if a.cmd == "explore":
        print(json.dumps(protocol.explore(df), indent=1))
    elif a.cmd == "freeze":
        print(json.dumps(protocol.freeze(df), indent=2))
    elif a.cmd == "evaluate-confirmatory":
        print(json.dumps(protocol.evaluate_confirmatory(df, a.allow_repeat), indent=1))
    elif a.cmd == "reproduce":
        ok = protocol.reproduce(df)
        print("identical to the committed report" if ok else "MISMATCH with the committed report")
        raise SystemExit(0 if ok else 1)
