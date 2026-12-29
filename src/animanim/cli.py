"""Command line: ``animanim scenes.py MyScene -q m``."""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from .config import QUALITIES
from .guides import export
from .prompt import Prompt
from .scene import Scene
from .studio import STAGES, produce
from .style import Style, find_style
from .styles import STYLES


def load_scenes(file: Path) -> dict[str, type[Scene]]:
    """The scenes defined in a Python file, in the order they are written."""
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[file.stem] = module
    sys.path.insert(0, str(file.parent.resolve()))
    spec.loader.exec_module(module)
    return {
        name: value
        for name, value in vars(module).items()
        if isinstance(value, type)
        and issubclass(value, Scene)
        and value.__module__ == module.__name__
    }


def open_file(path: Path) -> None:
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="animanim", description="Render anime scenes to video.")
    parser.add_argument("file", type=Path, nargs="?", help="Python file that defines scenes")
    parser.add_argument("scenes", nargs="*", help="scenes to render (default: every scene)")
    parser.add_argument(
        "-q",
        "--quality",
        choices=QUALITIES,
        default="h",
        help="l=480p, m=720p, h=1080p (default), k=4K",
    )
    parser.add_argument("--prompt", help="draw a character from a description, without a file")
    parser.add_argument("--style", help=f"art style: {', '.join(STYLES)}, or a style file (.json)")
    parser.add_argument("--fps", type=int, help="frames per second (default: 24)")
    parser.add_argument("-s", "--still", action="store_true", help="save only the last frame")
    parser.add_argument("-o", "--output", type=Path, help="output file, for a single scene")
    parser.add_argument("--stage", choices=STAGES, default="final",
                        help="show one stage of the production (default: final)")  # fmt: skip
    parser.add_argument("--studio", type=Path, metavar="FOLDER",
                        help="save every stage and a timing sheet")  # fmt: skip
    parser.add_argument("--guides", type=Path, metavar="FOLDER",
                        help="also save guides for an AI model to draw from")  # fmt: skip
    parser.add_argument("-p", "--preview", action="store_true", help="open the result")
    args = parser.parse_args(argv)

    if args.prompt is not None:
        if args.file:
            parser.error("--prompt doesn't go with a file")
        prompt = Prompt(args.prompt)
        if prompt.unknown:
            print(f"words without a meaning here: {', '.join(prompt.unknown)}", file=sys.stderr)
        found = {"Prompted": prompt.scene_class()}
    elif args.file is None:
        parser.error("give a file with scenes, or a description with --prompt")
    elif not args.file.is_file():
        parser.error(f"no such file: {args.file}")
    else:
        found = load_scenes(args.file)
    if not found:
        parser.error(f"{args.file} does not define a Scene")
    missing = [name for name in args.scenes if name not in found]
    if missing:
        parser.error(f"no scene named {', '.join(missing)}. Found: {', '.join(found)}")
    names = args.scenes or list(found)
    if args.output and len(names) > 1:
        parser.error("--output needs a single scene")

    style = None
    if args.style:
        try:
            is_file = args.style.endswith(".json")
            style = Style.load(args.style) if is_file else find_style(args.style)
        except (OSError, TypeError, ValueError) as error:
            parser.error(str(error))

    config = QUALITIES[args.quality]
    if args.fps is not None:
        if args.fps <= 0:
            parser.error("--fps must be positive")
        config = replace(config, fps=args.fps)
    if args.guides:
        for name in names:
            folder = args.guides if len(names) == 1 else args.guides / name
            for path in export(found[name], folder, config, style).values():
                print(path)
        return 0
    if args.studio:
        for name in names:
            folder = args.studio if len(names) == 1 else args.studio / name
            for path in produce(found[name], folder, config, style, still=args.still).values():
                print(path)
        return 0
    for name in names:
        scene = found[name](config)
        scene.stage = args.stage
        if style is not None:
            scene.style = style
        path = scene.render_still(args.output) if args.still else scene.render(args.output)
        print(path)
        if args.preview:
            open_file(path)
    return 0
