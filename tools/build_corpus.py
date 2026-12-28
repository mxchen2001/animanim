"""Measure anime faces from many sources, and write them to ``anime_faces.json``.

    python tools/build_corpus.py --models /tmp/models --sheets /tmp/sheets

There are two kinds of source. The heads in ``MODELS`` are 3D characters, so they can be turned to
any angle and read exactly. The faces in ``anime_drawings.json`` are drawings, with landmarks that
were read off them by eye. ``--models`` is where the models are kept, and they are downloaded if
they are missing. ``--sheets`` writes a picture of every model at every angle, with and without
hair, next to a file of landmarks that ``compare_face.py`` can read.

A view of a face is a dict of landmarks in pixels, with y downwards and the head turned to the
right. It has the names that ``compare_face.py`` uses, and these:

``lids``   the top and bottom of the open eye, without lashes
``iris``   the two sides of the iris of the near eye
``brow``   the height of the middle of the eyebrow
``lips``   the two corners of the mouth
``mid``    the middle of the base of the nose, and of the mouth, across
``sides``  the two sides of the face at the height of the eyes, and of the mouth
``crown``  the top of the skull, under the hair
"""

import argparse
import hashlib
import json
import math
import struct
import urllib.request
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import skia

HERE = Path(__file__).parent
CORPUS, DRAWINGS = HERE / "anime_faces.json", HERE / "anime_drawings.json"
ANGLES = (0, 15, 25, 35, 45, 55, 65, 75, 90)
HOME = "https://github.com/madjin/vrm-samples"
COMMIT = "e16eb187100149a315ad92c3c9968f1d5baa6c7d"
#: Sample characters by the VRoid Project (pixiv). The first group is in the public domain. The
#: second may be used, changed and shared, but its makers keep the copyright. Two more, Darkness
#: Shibu and HairSample_Female, have the head of Shibu, so they would only count it three times.
MODELS = {
    "vita": ("beta/Vita", "CC0 1.0"),
    "vivi": ("beta/Vivi", "CC0 1.0"),
    "victoria": ("beta/Victoria_Rubin", "CC0 1.0"),
    "shino": ("beta/Sendagaya_Shino", "CC0 1.0"),
    "shibu": ("beta/Sendagaya_Shibu", "CC0 1.0"),
    "sample-male": ("beta/HairSample_Male", "CC0 1.0"),
    "fumiriya": ("beta/Sakurada_Fumiriya", "CC0 1.0"),
    "sample-a": ("stable/AvatarSample_A", "VRoid sample model terms"),
    "sample-b": ("stable/AvatarSample_B", "VRoid sample model terms"),
    "sample-c": ("stable/AvatarSample_C", "VRoid sample model terms"),
}
#: What each material of a model draws, by a part of its name.
KINDS = {
    "EyeWhite": "white",
    "EyeIris": "iris",
    "EyeHighlight": "glint",
    "Eyeline": "lash",
    "Eyelash": "lash",
    "FaceBrow": "brow",
    "FaceMouth": "mouth",
    "HAIR": "hair",
    "SKIN": "skin",
}
NAMES = ("none", "skin", "ear", "mouth", "white", "iris", "glint", "lash", "brow", "hair", "other")
#: Half the height of the picture that a face is measured in, in metres.
REACH = 0.17


def load(path: Path) -> list[dict]:
    """The meshes of a VRM model, facing the viewer, as ``kind, points, uv, faces, texture``."""
    data = path.read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    info, data = json.loads(data[20 : 20 + length]), data[28 + length :]

    def table(index):
        entry = info["accessors"][index]
        view = info["bufferViews"][entry["bufferView"]]
        kind = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[entry["componentType"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[entry["type"]]
        start = view.get("byteOffset", 0) + entry.get("byteOffset", 0)
        return np.frombuffer(data, kind, entry["count"] * width, start).reshape(-1, width)

    textures = {}

    def texture(material):
        base = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if base is None:
            return np.full((1, 1, 4), 255, np.uint8)
        source = info["textures"][base["index"]]["source"]
        if source not in textures:
            view = info["bufferViews"][info["images"][source]["bufferView"]]
            start = view.get("byteOffset", 0)
            # Skia decodes later, so it needs its own copy of the bytes.
            encoded = skia.Data.MakeWithCopy(data[start : start + view["byteLength"]])
            picture = skia.Image.MakeFromEncoded(encoded)
            half = picture.resize(picture.width() // 2, picture.height() // 2)
            textures[source] = half.toarray(colorType=skia.kRGBA_8888_ColorType)
        return textures[source]

    parts, ears = [], 0
    for mesh in info["meshes"]:
        for piece in mesh["primitives"]:
            material = info["materials"][piece["material"]]
            kind = next((k for word, k in KINDS.items() if word in material["name"]), "other")
            face = mesh["name"].startswith("Face")
            if face and kind == "skin":  # The skin of the face comes first, and then the ears.
                kind, ears = ("ear" if ears else "skin"), ears + 1
            parts.append(
                {
                    "kind": kind,
                    "face": face,
                    "points": table(piece["attributes"]["POSITION"]) * (-1.0, 1.0, -1.0),
                    "uv": table(piece["attributes"]["TEXCOORD_0"]),
                    "faces": table(piece["indices"]).reshape(-1, 3).astype(int),
                    "texture": texture(material),
                    "tint": material.get("pbrMetallicRoughness", {}).get(
                        "baseColorFactor", [1, 1, 1, 1]
                    )[:3],
                }
            )
    return parts


def turned(points: np.ndarray, yaw: float) -> np.ndarray:
    a = math.radians(yaw)
    x, y, z = points.T
    return np.stack([x * math.cos(a) + z * math.sin(a), y, z * math.cos(a) - x * math.sin(a)], 1)


def render(parts, yaw: float, middle: float, size: int, hair: bool = True) -> tuple:
    """A square picture around ``middle``, with the kind and the side of what each pixel shows."""
    depth, scale = np.full((size, size), -9.0), size / (2 * REACH)
    kinds, sides = np.zeros((size, size), np.uint8), np.zeros((size, size), np.int8)
    picture = np.full((size, size, 3), 255, np.uint8)
    for part in parts:
        kind, texture = part["kind"], part["texture"]
        if kind == "hair" and not hair:
            continue
        points = turned(part["points"], yaw)
        x, y = points[:, 0] * scale + size / 2, (middle - points[:, 1]) * scale + size / 2
        faces = part["faces"]
        x, y, z, uv = x[faces], y[faces], points[:, 2][faces], part["uv"][faces]
        area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
        shown = (abs(area) > 1e-6) & (x.max(1) > 0) & (x.min(1) < size)
        shown &= (y.max(1) > 0) & (y.min(1) < size)
        if kind in ("skin", "ear", "white", "iris", "mouth"):  # Only the outside of a surface.
            shown &= area < 0
        # Lashes and brows lie so close to the skin that they need a nudge to stay in front.
        nudge = {"lash": 0.0012, "brow": 0.004, "glint": 0.001}.get(kind, 0)
        tall, wide = texture.shape[:2]
        for i in np.flatnonzero(shown):
            left, right = max(int(x[i].min()), 0), min(int(x[i].max()) + 2, size)
            top, bottom = max(int(y[i].min()), 0), min(int(y[i].max()) + 2, size)
            px, py = np.arange(left, right) + 0.5, (np.arange(top, bottom) + 0.5)[:, None]
            (ax, bx, cx), (ay, by, cy) = x[i], y[i]
            b = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / area[i]
            c = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / area[i]
            a = 1 - b - c
            near = a * z[i, 0] + b * z[i, 1] + c * z[i, 2] + nudge
            inside = (a >= -1e-4) & (b >= -1e-4) & (c >= -1e-4)
            rows, columns = np.nonzero(inside & (near > depth[top:bottom, left:right]))
            if not len(rows):
                continue
            at = np.stack([a, b, c], -1)[rows, columns] @ uv[i]
            color = texture[(at[:, 1] % 1 * tall).astype(int), (at[:, 0] % 1 * wide).astype(int)]
            solid = color[:, 3] > 110
            rows, columns, color = rows[solid], columns[solid], color[solid]
            place = rows + top, columns + left
            depth[place], kinds[place] = near[rows, columns], NAMES.index(kind)
            sides[place] = 1 if part["points"][faces[i], 0].mean() > 0 else -1
            picture[place] = color[:, :3] * part["tint"]
    return picture, kinds, sides


def holes(points: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    """The loops where a surface ends, each as an array of points."""
    points, index = np.unique(points.round(5), axis=0, return_inverse=True)
    faces = index.reshape(-1)[faces]
    edges = Counter(tuple(sorted((f[i], f[i - 1]))) for f in faces.tolist() for i in range(3))
    links: dict[int, set] = {}
    for (a, b), count in edges.items():
        if count == 1:
            links.setdefault(a, set()).add(b)
            links.setdefault(b, set()).add(a)
    loops = []
    while links:
        loop, todo = set(), [next(iter(links))]
        while todo:
            if (here := todo.pop()) not in loop:
                loop.add(here)
                todo += links.pop(here)
        loops.append(points[sorted(loop)])
    return loops


def bearings(parts) -> dict:
    """The points of a face that a picture doesn't show: the nose, the mouth and the chin."""
    skin = next(part for part in parts if part["face"] and part["kind"] == "skin")
    used = np.unique(skin["points"][np.unique(skin["faces"])], axis=0)
    small = [loop for loop in holes(skin["points"], skin["faces"]) if np.ptp(loop[:, 0]) < 0.08]
    mouth = min(small, key=lambda loop: loop[:, 1].mean())
    lips = mouth[mouth[:, 0].argmin()], mouth[mouth[:, 0].argmax()]
    line = used[(abs(used[:, 0]) < 0.0012) & (used[:, 2] > 0.05)]
    line = line[np.argsort(-line[:, 1])]
    level = mouth[:, 1].mean()
    eyes = np.mean([loop[:, 1].mean() for loop in small if loop is not mouth])
    nose = line[(line[:, 1] < eyes) & (line[:, 1] > level + 0.004)]
    tip = nose[nose[:, 2].argmax()]
    below = nose[nose[:, 1] < tip[1]]
    # The base of the nose is where the line from its tip to the lip is furthest from the skin.
    (_, y0, z0), (_, y1, z1) = tip, below[-1]
    base = below[((z0 - z1) * (below[:, 1] - y1) - (y0 - y1) * (below[:, 2] - z1)).argmax()]
    return {
        "nose": base,
        "tip": tip,
        "lips": np.array(lips),
        "mouth": mouth[abs(mouth[:, 0]).argsort()[:4]].mean(axis=0),
        "chin": line[line[:, 1].argmin()],
        "middle": (used[:, 1].min() + used[:, 1].max()) / 2 + 0.02,
    }


def read(parts, yaw: float, size: int = 800) -> dict:
    """The landmarks of a model that is turned by ``yaw`` degrees."""
    fixed = bearings(parts)
    scale, middle = size / (2 * REACH), fixed["middle"]

    def at(point):
        x, y, _ = turned(np.atleast_2d(point), yaw)[0]
        return x * scale + size / 2, (middle - y) * scale + size / 2

    _, kinds, sides = render(parts, yaw, middle, size, hair=False)
    _, haired, _ = render(parts, yaw, middle, size)

    def where(*names, side=None, picture=kinds):
        found = np.isin(picture, [NAMES.index(name) for name in names])
        return np.nonzero(found if side is None else found & (sides == side))

    view = {"yaw": yaw}
    skull = where("skin", "white", "iris", "glint", "lash", "brow", "mouth")
    rows, columns = where("hair", "skin", picture=haired)
    head = rows < at(fixed["chin"])[1]
    view["top"], view["crown"] = rows.min(), skull[0].min()
    view["hair"] = columns[head].min(), columns[head].max() + 1
    (chin_x, chin), (nose_x, nose) = at(fixed["chin"]), at(fixed["nose"])
    mouth_x, mouth = at(fixed["mouth"])
    view |= {"chin": chin, "chin_x": chin_x, "nose": nose, "mouth": mouth, "mid": (nose_x, mouth_x)}
    if yaw < 80:
        view["lips"] = at(fixed["lips"][0])[0], at(fixed["lips"][1])[0]
    for name, side in (("near", -1), ("far", 1)):
        rows, columns = where("white", "iris", "glint", side=side)
        if len(rows) < 12:  # The nose hides it.
            continue
        view[name] = columns.min(), columns.max() + 1
        if name == "near":
            view["lids"] = rows.min(), rows.max() + 1
            view["eye"] = np.mean(view["lids"])
            columns = where("iris", side=side)[1]
            view["iris"] = columns.min(), columns.max() + 1
            brow = where("brow", side=side)[0]
            if len(brow):  # Some are too faint to see.
                view["brow"] = brow.mean()
    rows, columns = where("ear", side=-1)
    view["ear"] = columns.min(), columns.max() + 1, rows.min(), rows.max() + 1

    def edge(level):
        across = skull[1][abs(skull[0] - level) < 1.5]
        return across.min(), across.max() + 1

    if yaw:
        view["edge"] = edge(view["eye"])[1]
        view["tip"] = max(
            edge(level)[1] for level in np.linspace(view["eye"] * 0.8 + nose * 0.2, nose, 20)
        )
    else:
        view["sides"] = *edge(view["eye"]), *edge(mouth)
    return {name: np.round(value, 1).tolist() for name, value in view.items()}


def fetch(name: str, folder: Path) -> Path:
    path = folder / f"{name}.vrm"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        raw = HOME.replace("github.com", "raw.githubusercontent.com")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(f"{raw}/{COMMIT}/vroid/{MODELS[name][0]}.vrm", part)
        part.rename(path)
    return path


def sheet(name: str, parts, views: list[dict], folder: Path, cell: int = 400):
    """The head at every angle, with and without hair, and the landmarks of the first row."""
    middle = bearings(parts)["middle"]
    rows = [
        np.hstack([render(parts, view["yaw"], middle, cell, hair)[0] for view in views])
        for hair in (True, False)
    ]
    pixels = np.dstack([np.vstack(rows), np.full((cell * 2, cell * len(views)), 255, np.uint8)])
    picture = skia.Image.fromarray(
        np.ascontiguousarray(pixels), colorType=skia.kRGBA_8888_ColorType
    )
    picture.save(str(folder / f"{name}.png"), skia.kPNG)

    def shrink(value):
        return (
            [shrink(v) for v in value] if isinstance(value, list) else round(value * cell / 800, 1)
        )

    marks = [{k: v if k == "yaw" else shrink(v) for k, v in view.items()} for view in views]
    text = json.dumps({"image": f"{name}.png", "cell": [cell, cell], "views": marks}, indent=1)
    (folder / f"{name}.json").write_text(text + "\n")


def measure_model(job) -> dict:
    name, folder, sheets = job
    path = fetch(name, folder)
    parts = load(path)
    views = [read(parts, yaw) for yaw in ANGLES]
    if sheets:
        sheet(name, parts, views, sheets)
    source, licence = MODELS[name]
    return {
        "name": name,
        "kind": "model",
        "credit": "VRoid Project (pixiv)",
        "licence": licence,
        "source": f"{HOME}/blob/{COMMIT}/vroid/{source}.vrm",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "views": views,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--models", type=Path, required=True, help="folder for the 3D models")
    parser.add_argument("--sheets", type=Path, help="folder for pictures of the models")
    parser.add_argument("-o", "--output", type=Path, default=CORPUS)
    args = parser.parse_args()
    if args.sheets:
        args.sheets.mkdir(parents=True, exist_ok=True)
    with Pool() as pool:
        faces = pool.map(measure_model, [(n, args.models, args.sheets) for n in MODELS], 1)
    if DRAWINGS.exists():
        faces += [{"kind": "drawing", **face} for face in json.loads(DRAWINGS.read_text())]
    lines = ",\n".join(json.dumps(face, ensure_ascii=False) for face in faces)
    args.output.write_text(f'{{"faces": [\n{lines}\n]}}\n')
    print(f"{len(faces)} faces, {sum(len(f['views']) for f in faces)} views, in {args.output}")


if __name__ == "__main__":
    main()
