"""CLI for discovering methods and optional execution backends."""
from __future__ import annotations
import argparse
import json
from .backends import available_backends
from .catalog import get_method, list_methods

def main():
    parser = argparse.ArgumentParser(prog="steering-toolbox")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="List steering methods")
    listing.add_argument("--modality", choices=("LLM", "VLM"))
    listing.add_argument("--status", choices=("native", "adapter", "reference"))
    show = sub.add_parser("show", help="Show one method")
    show.add_argument("name")
    sub.add_parser("backends", help="Check optional backend availability")
    args = parser.parse_args()
    if args.command == "list":
        print(json.dumps(list_methods(modality=args.modality, status=args.status), indent=2))
    elif args.command == "show":
        print(json.dumps(get_method(args.name), indent=2))
    else:
        print(json.dumps(available_backends(), indent=2))

if __name__ == "__main__":
    main()
