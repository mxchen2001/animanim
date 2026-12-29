"""Score how good pictures look as anime, and how free they are of uncanny flaws.

    pip install onnxruntime safetensors
    python tools/score_anime.py PICTURE... -o scores.json

Unlike ``compare_prompts.py``, this needs no reference: it doesn't ask what a picture is like, but
how well it is drawn. Every picture gets two scores from 0 to 100, and their average:

- **quality**: what two open models trained on ratings of anime art think of it, half each:
  ``Eugeoter/waifu-scorer-v3`` and ``deepghs/anime_aesthetic``
- **clean**: how little it looks like a drawing with something wrong. ``anime_flaws.npz`` holds a
  direction in the space of CLIP ViT-L/14, learned from drawings and copies of them that each have
  one flaw: an eye too low, bigger or tilted, a clipped iris, a mouth off centre, a stretched or
  melted face, smudges, doubled or jagged lines

Give it pictures of a head that fill the frame, as that is what it was tested on, and compare
averages over several pictures: differences of a few points in one picture mean little. The models
(1.6 GB) are downloaded from Hugging Face once, and run on this computer.
"""

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import skia

HERE = Path(__file__).parent
CACHE = Path.home() / ".cache" / "animanim"
MODELS = {
    "clip.onnx": "Xenova/clip-vit-large-patch14/resolve/main/onnx/vision_model.onnx",
    "waifu.safetensors": "Eugeoter/waifu-scorer-v3/resolve/main/model.safetensors",
    "aesthetic.onnx": "deepghs/anime_aesthetic/resolve/main/swinv2pv3_v0_448_ls0.2_x/model.onnx",
}
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711])


def model(name: str) -> Path:
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {MODELS[name]}")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(f"https://huggingface.co/{MODELS[name]}", part)
        part.rename(path)
    return path


def load(path: Path) -> skia.Image:
    """The middle square of a picture, on white."""
    image = skia.Image.open(str(path))
    size = min(image.width(), image.height())
    surface = skia.Surface(size, size)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorWHITE)
    canvas.drawImage(image, (size - image.width()) / 2, (size - image.height()) / 2)
    return surface.makeImageSnapshot()


def _triangle(x: np.ndarray) -> np.ndarray:
    return np.maximum(1 - x, 0)


def _cubic(x: np.ndarray) -> np.ndarray:
    near, far = (1.5 * x - 2.5) * x * x + 1, ((-0.5 * x + 2.5) * x - 4) * x + 2
    return np.where(x < 1, near, np.where(x < 2, far, 0))


def pixels(image: skia.Image, size: int, kernel=_cubic) -> np.ndarray:
    """The picture at another size, as numbers from 0 to 1.

    Every pixel counts, as in the pictures the models learned from. Skia's own filters leave some
    out when a picture gets smaller, which is enough to move the scores by several points.
    """
    rgb = image.toarray(colorType=skia.kRGBA_8888_ColorType)[..., :3].astype(float)
    step = len(rgb) / size
    centres = (np.arange(size) + 0.5) * step
    weights = kernel(np.abs(np.arange(len(rgb)) + 0.5 - centres[:, None]) / max(step, 1))
    weights /= weights.sum(1, keepdims=True)
    across = np.clip(np.tensordot(rgb, weights, (1, 1)), 0, 255).round()  # rows, colours, columns
    return np.clip(np.tensordot(weights, across, (1, 0)), 0, 255).round().transpose(0, 2, 1) / 255


class Judge:
    def __init__(self):
        import onnxruntime
        from safetensors.numpy import load_file

        self.clip = onnxruntime.InferenceSession(str(model("clip.onnx")))
        self.aesthetic = onnxruntime.InferenceSession(str(model("aesthetic.onnx")))
        self.waifu = load_file(model("waifu.safetensors"))
        self.flaws = np.load(HERE / "anime_flaws.npz")

    def _run(self, session, x: np.ndarray) -> np.ndarray:
        name = session.get_inputs()[0].name
        return session.run(None, {name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]

    def look(self, image: skia.Image) -> np.ndarray:
        """Where the picture lies in the space of CLIP."""
        found = self._run(self.clip, (pixels(image, 224) - CLIP_MEAN) / CLIP_STD)
        return found / np.linalg.norm(found)

    def _waifu(self, x: np.ndarray) -> float:
        """The rating from 0 to 10, by a small network on top of CLIP."""
        net = self.waifu
        for layer in (0, 4, 8, 12, 16):
            x = net[f"layers.{layer}.weight"] @ x + net[f"layers.{layer}.bias"]
            x = np.maximum(x, 0)
            if layer < 16:
                norm = {k: net[f"layers.{layer + 2}.{k}"]
                        for k in ("running_mean", "running_var", "weight", "bias")}  # fmt: skip
                x = (x - norm["running_mean"]) / np.sqrt(norm["running_var"] + 1e-5)
                x = x * norm["weight"] + norm["bias"]
        return float((net["layers.18.weight"] @ x + net["layers.18.bias"])[0])

    def score(self, image: skia.Image) -> dict[str, float]:
        look = self.look(image)
        waifu = np.clip(self._waifu(look) / 10, 0, 1)
        # How likely each grade is, from "masterpiece" down to "worst".
        grades = self._run(self.aesthetic, pixels(image, 448, _triangle) * 2 - 1)
        aesthetic = float(grades @ np.arange(6, -1, -1)) / 6
        flaws = self.flaws
        clean = 1 / (1 + np.exp(-(look @ flaws["way"] - flaws["middle"])))
        quality = 50 * (waifu + aesthetic)
        scores = {"quality": quality, "clean": 100 * clean, "total": quality / 2 + 50 * clean}
        return {name: round(float(value), 1) for name, value in scores.items()}


def line(name: str, scores: dict[str, float]) -> str:
    return f"{name:30}" + "".join(f"{key} {value:5.1f}  " for key, value in scores.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("pictures", type=Path, nargs="+", help="pictures of one head each")
    parser.add_argument("-o", "--output", type=Path, help="save the scores, as JSON")
    args = parser.parse_args()
    judge, results = Judge(), {}
    for path in args.pictures:
        results[str(path)] = scores = judge.score(load(path))
        print(
            f"{path.name:30}" + "".join(f"{name} {value:5.1f}  " for name, value in scores.items())
        )
    average = {
        name: round(float(np.mean([scores[name] for scores in results.values()])), 1)
        for name in ("quality", "clean", "total")
    }
    print(line("average", average))
    if args.output:
        out = {"average": average, "pictures": results}
        args.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
