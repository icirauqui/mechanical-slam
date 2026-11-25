"""Command-line entry point for catalogue preparation and RGB-D replay."""

import argparse
from pathlib import Path

from .paper3 import ARMS, Catalogue, prepare, use_workspace
from .stream import play


def main():
    parser = argparse.ArgumentParser(prog="mslam")
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("workspace", type=Path)
    preparation.add_argument("geometry", type=Path)
    preparation.add_argument("catalogues", type=Path)
    preparation.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    run = commands.add_parser("play")
    run.add_argument("native", type=Path)
    run.add_argument("sequence", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--workspace", type=Path)
    run.add_argument("--catalogue", type=Path)
    run.add_argument("--arm", choices=(*ARMS, "rigid", "geometry", "independent", "unfused", "one_event"),
                     default="rigid")
    run.add_argument("--paced", action="store_true")
    run.add_argument("--viewer-feed", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.workspace.resolve(), args.geometry, args.catalogues, args.arms)
    else:
        catalogue = None
        if args.catalogue:
            if not args.workspace:
                parser.error("--catalogue requires --workspace")
            use_workspace(args.workspace.resolve())
            catalogue = Catalogue.read(args.catalogue)
        elif args.arm != "rigid":
            parser.error("deformable arms need a catalogue for the surveyed rest surface")
        play(args.native, args.sequence, args.output, catalogue, args.arm, args.paced, args.viewer_feed)


if __name__ == "__main__":
    main()
