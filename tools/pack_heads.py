"""Pack the sculpted heads and hair that characters are drawn from.

    python tools/pack_heads.py --models /tmp/models

The source is the sample characters of the VRoid Project (pixiv) that are in the public domain
under CC0 1.0, the same files that ``build_corpus.py`` measures. Only what the library draws is
kept: the shape of the face with its expressions, and the hair. The result goes to
``src/animanim/meshes``.

Heads are moved into the units of a character: the crown is at ``CROWN``, the chin at ``CHIN``,
and the middle of the skull is the origin. Every mesh is stored as 16 bit integers.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from build_corpus import MODELS, fetch, load

CROWN, CHIN, STEP = 1.36, -1.22, 1 / 6000
HEADS = {"soft": "shino", "sharp": "sample-male"}
HAIR = {
    "long": "shino", "fluffy": "vita", "buns": "vivi", "ponytail": "victoria", "bob": "shibu",
    "messy": "sample-male", "short": "fumiriya",
}  # fmt: skip
OUT = Path(__file__).parent.parent / "src" / "animanim" / "meshes"
#: The surfaces of a face. The mouth is split into the dark inside, the tongue and the teeth.
KINDS = ("skin", "ear", "white", "iris", "lash", "mouth", "tongue", "teeth")


def extras(path: Path) -> list[tuple[np.ndarray, dict]]:
    """The normals and the expressions of each mesh that ``load`` returns, in the same order."""
    data = path.read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    info, data = json.loads(data[20 : 20 + length]), data[28 + length :]
    if info["extensions"]["VRM"]["meta"]["licenseName"] != "CC0":
        raise SystemExit(f"{path.name} is not in the public domain")

    def table(index):
        entry = info["accessors"][index]
        view = info["bufferViews"][entry["bufferView"]]
        start = view.get("byteOffset", 0) + entry.get("byteOffset", 0)
        return np.frombuffer(data, "<f4", entry["count"] * 3, start).reshape(-1, 3)

    out = []
    for mesh in info["meshes"]:
        for piece in mesh["primitives"]:
            names = piece.get("extras", {}).get("targetNames") or []
            shapes = {
                name.split("Fcl_")[1]: table(target["POSITION"]) * (-1.0, 1.0, -1.0)
                for name, target in zip(names, piece.get("targets", []), strict=False)
                if "Fcl_" in name
            }
            out.append((table(piece["attributes"]["NORMAL"]) * (-1.0, 1.0, -1.0), shapes))
    return out


def compact(points, faces, *others):
    """Drop the points that no face uses."""
    used = np.unique(faces)
    place = np.full(len(points), -1)
    place[used] = np.arange(len(used))
    return points[used], place[faces], *(o[used] for o in others)


def is_skull(part) -> bool:
    """The face, or the back of the skull, which these models keep with the body."""
    return part["kind"] == "skin" and (part["face"] or len(part["faces"]) < 400)


def frame(parts) -> tuple[np.ndarray, float]:
    """What to subtract from a model, and then multiply by, to bring it into character units."""
    skin = [p["points"][np.unique(p["faces"])] for p in parts if is_skull(p)]
    face, skull = skin[0], np.concatenate(skin)
    top, bottom = skull[:, 1].max(), face[face[:, 2] > np.median(face[:, 2])][:, 1].min()
    scale = (CROWN - CHIN) / (top - bottom)
    brow = face[abs(face[:, 1] - bottom - 0.65 * (top - bottom)) < 0.02][:, 2].max()
    return np.array([0, top - CROWN / scale, (skull[:, 2].min() + brow) / 2]), scale


def small(values) -> np.ndarray:
    return np.round(np.asarray(values) / STEP).astype(np.int16)


def on_mesh(parts, uv) -> tuple:
    """The face that covers a point of the texture, and the weights of its corners."""
    a, b, c = (parts["uv"][parts["faces"][:, i]] for i in range(3))
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    d = np.where(abs(d) < 1e-12, np.inf, d)
    v = ((uv[0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (uv[1] - a[:, 1])) / d
    w = ((b[:, 0] - a[:, 0]) * (uv[1] - a[:, 1]) - (uv[0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
    inside = np.minimum(np.minimum(v, w), 1 - v - w)
    best = int(inside.argmax())
    return parts["faces"][best], np.array([1 - v[best] - w[best], v[best], w[best]])


def pack_head(path: Path) -> dict:
    parts, more = load(path), extras(path)
    move, scale = frame(parts)
    points, normals, faces, kinds, uv, shapes, marks = [], [], [], [], [], {}, {}
    count = 0

    def add(q, n, coordinates, morphs):
        nonlocal count
        points.append((q - move) * scale), normals.append(n), uv.append(coordinates)
        for name, change in morphs.items():
            shapes.setdefault(name, []).append((count, change * scale))
        count += len(q)
        return count - len(q)

    for part, (normal, morphs) in zip(parts, more, strict=True):
        kind = part["kind"]
        if not (part["face"] or is_skull(part)) or kind not in (*KINDS, "brow"):
            continue
        names = list(morphs)
        q, f, n, t, *changes = compact(
            part["points"], part["faces"], normal, part["uv"], *morphs.values()
        )
        changes = dict(zip(names, changes, strict=True))
        whole = {"faces": f, "uv": t}
        texture = part["texture"]
        tall, wide = texture.shape[:2]

        def sample(spots, name, whole=whole, q=q, n=n, t=t, changes=changes):
            """Follow places on the texture, as points that move with the face."""
            at = [on_mesh(whole, spot) for spot in spots]
            corner, weight = np.array([a for a, _ in at]), np.array([w for _, w in at])[..., None]
            first = add(
                (q[corner] * weight).sum(1), (n[corner] * weight).sum(1),
                (t[corner] * weight).sum(1),
                {k: (v[corner] * weight).sum(1) for k, v in changes.items()},
            )  # fmt: skip
            marks[name] = [first, first + len(spots)]

        if kind == "brow":  # A brow is drawn by its two edges, read off the texture.
            solid = texture[..., 3] > 70
            for name, (left, right) in {"brow 0": (0, 0.5), "brow 1": (0.5, 1)}.items():
                columns = [
                    c for c in range(int(left * wide), int(right * wide)) if solid[:, c].any()
                ]
                picked = np.linspace(columns[0] + 1, columns[-1] - 1, 9).astype(int)
                rows = [np.flatnonzero(solid[:, c]) for c in picked]
                top = [
                    ((c + 0.5) / wide, r.min() / tall) for c, r in zip(picked, rows, strict=True)
                ]
                low = [
                    ((c + 0.5) / wide, r.max() / tall) for c, r in zip(picked, rows, strict=True)
                ]
                sample(top + low, name)
            continue
        first = add(q, n, t, changes)
        if kind == "mouth":
            middle = t[f].mean(1) % 1
            shade = texture[(middle[:, 1] * tall).astype(int), (middle[:, 0] * wide).astype(int)]
            red, green = shade[:, 0].astype(int), shade[:, 1].astype(int)
            label = np.where(green > 150, 7, np.where((red > 190) & (green > 60), 6, 5))
        else:
            label = np.full(len(f), KINDS.index(kind))
        faces.append(f + first), kinds.append(label)
        if kind == "lash":
            alpha = texture[..., 3]
            marks.setdefault("lash", []).append([first, count])
            shapes.setdefault("alpha", []).append(alpha[::1, ::2])
        if kind == "skin" and part["face"]:  # The lines that the texture draws on the face.
            sample([(0.5 + 0.045 * k / 5, 0.757) for k in range(-5, 6)], "mouth")
            sample([(0.5, v) for v in np.linspace(0.652, 0.684, 5)], "nose")
            sample([(0.5 + side * 0.18, 0.655) for side in (-1, 1)], "cheeks")
        if kind == "iris":
            p = (q - move) * scale
            for side in (0, 1):
                half = p[p[:, 0] > 0] if side else p[p[:, 0] <= 0]
                low, high = half.min(0), half.max(0)
                marks[f"iris {side}"] = [*((low + high) / 2).tolist(), *((high - low) / 2).tolist()]
    alphas = shapes.pop("alpha")
    out = {
        "points": small(np.concatenate(points)),
        "normals": np.round(np.concatenate(normals) * 127).astype(np.int8),
        "uv": np.round(np.clip(np.concatenate(uv), 0, 1) * 65535).astype(np.uint16),
        "faces": np.concatenate(faces).astype(np.uint16),
        "kinds": np.concatenate(kinds).astype(np.uint8),
        "marks": np.frombuffer(json.dumps(marks).encode(), np.uint8),
        "lash 0": alphas[0], "lash 1": alphas[1],
    }  # fmt: skip
    for name, pieces in shapes.items():
        if not name.startswith(("BRW", "EYE", "MTH")):
            continue
        change = np.zeros((count, 3))
        for first, piece in pieces:
            change[first : first + len(piece)] = piece
        moved = np.flatnonzero(abs(change).max(1) > 2 * STEP)
        if len(moved):
            out[f"at {name}"] = moved.astype(np.uint16)
            out[f"by {name}"] = small(change[moved])
    return out


def pack_hair(path: Path) -> dict:
    parts, more = load(path), extras(path)
    move, scale = frame(parts)
    points, normals, faces, strands, count = [], [], [], [], 0
    for part, (normal, _) in zip(parts, more, strict=True):
        if part["kind"] != "hair":
            continue
        q, f, n = compact(part["points"], part["faces"], normal)
        points.append((q - move) * scale), normals.append(n), faces.append(f + count)
        strands.append(np.full(len(q), len(strands)))
        count += len(q)
    return {
        "points": small(np.concatenate(points)),
        "normals": np.round(np.concatenate(normals) * 127).astype(np.int8),
        "faces": np.concatenate(faces).astype(np.uint16 if count < 65536 else np.uint32),
        "strands": np.concatenate(strands).astype(np.uint8),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", type=Path, default=Path("/tmp/models"))
    args = parser.parse_args()
    args.models.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for table, prefix, pack in ((HEADS, "head", pack_head), (HAIR, "hair", pack_hair)):
        for name, source in table.items():
            assert MODELS[source][1] == "CC0 1.0"
            file = OUT / f"{prefix}_{name}.npz"
            data = pack(fetch(source, args.models))
            np.savez_compressed(file, **data)
            print(f"{file.name}: {len(data['points'])} points, {file.stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
