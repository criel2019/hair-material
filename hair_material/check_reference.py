"""Check that a painted reference still matches the mesh before baking with it.

A reference painted over a base render from analyze_hair must keep that render's silhouette.
This reads the image the way bake_hair does and measures its silhouette IoU against the mesh:
the whole hair seen from --view, or the faces of one hidden layer with --layer.
Exit status 0 when the IoU reaches --minimum, 2 when it does not.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .glb import load_surface
from .reference import HairstyleReference, layer_projection

MINIMUM = .90


def check(mesh, image, nodes=(), view=(0., 0., 1.), layer=None, crop=None):
    xyz, _, faces, _, _ = load_surface(mesh, list(nodes))
    if layer is None:
        reference = HairstyleReference.load(image, crop)
        return float(reference.projection(xyz, faces, np.asarray(view, np.float32)).iou)
    spec = json.loads(Path(layer).read_text(encoding="utf-8"))
    projection, _ = layer_projection(HairstyleReference.load(image, None), xyz, faces, spec)
    return float(projection.iou)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--node", action="append", default=[], help="Exact source node name, repeatable.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--view", nargs=3, type=float, default=(0., 0., 1.), metavar=("X", "Y", "Z"),
                        help="Camera direction of an outer reference (default: front, +Z).")
    target.add_argument("--layer", type=Path, help="Layer JSON written by analyze_hair.")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--minimum", type=float, default=MINIMUM)
    settings = parser.parse_args()
    try:
        iou = check(settings.mesh, settings.image, settings.node, settings.view, settings.layer, settings.crop)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Reference check failed: {exc}\n")
    passed = iou >= settings.minimum
    print(json.dumps({"image": str(settings.image), "iou": round(iou, 4), "minimum": settings.minimum,
                      "pass": bool(passed)}))
    sys.exit(0 if passed else 2)


if __name__ == "__main__":
    main()
