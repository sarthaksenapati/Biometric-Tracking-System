"""Manage people from the command line.

    python -m utils.admin_controls list
    python -m utils.admin_controls name Person_2 Ranjan      enrol an unknown person
    python -m utils.admin_controls rename Ranjan "Ranjan K"
    python -m utils.admin_controls delete Ranjan             erase face, body and history
    python -m utils.admin_controls clear_cache
    python -m utils.admin_controls reset_unknown

name, clear_cache and reset_unknown need the tracker to be running.
"""

import argparse
import sys

from storage.db import Database


def show(db: Database):
    print("Enrolled:")
    for p in db.list_persons():
        print(f"  {p['name']:20s} {', '.join(p['modalities'])}")
    print("Unknown (from the last tracker update):")
    for u in (db.live_state() or {}).get("unknown_people", []):
        print(f"  {u['label']:20s} {u['faces']} face samples"
              f"{'' if u['ready'] else '  (not enough to name yet)'}")


def main(argv=None, db: Database | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for command, args in (("name", ("label", "new_name")), ("rename", ("old", "new_name")),
                          ("delete", ("person",)), ("clear_cache", ()),
                          ("reset_unknown", ())):
        p = sub.add_parser(command)
        for arg in args:
            p.add_argument(arg)
    args = parser.parse_args(argv)
    db = db or Database()

    try:
        if args.command == "list":
            show(db)
            return 0
        if args.command == "rename":
            db.rename_person(args.old, args.new_name)
            print(f"OK: {args.old} renamed to {args.new_name}")
            return 0
        if args.command == "delete":
            db.delete_person(args.person)
            print(f"OK: {args.person} and their history were erased")
            return 0
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    extra = {"label": args.label, "name": args.new_name} if args.command == "name" else {}
    result = db.wait_for_command(db.send_command(args.command, **extra))
    print(result or "Error: the tracker did not answer. Is it running?")
    return 0 if result and result.startswith("OK") else 1


if __name__ == "__main__":
    sys.exit(main())
