"""Score and compose declared review crops; reference images are evaluation only."""
import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image, ImageDraw


def crop_image(path, view, box):
    image = Image.open(path).convert("RGBA")
    if view == "front":
        image = image.transpose(Image.Transpose.ROTATE_180)
    image = image.crop(tuple(box))
    background = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(background, image).convert("RGB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    boxes = json.loads(args.crops.read_text())
    torch.set_num_threads(3)
    net = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval()

    def tensor(image):
        values = np.array(image, dtype=np.float32).transpose(2, 0, 1) / 255
        return torch.from_numpy(values.copy()).unsqueeze(0) * 2 - 1

    rows = []
    with torch.inference_mode():
        for region, (view, box) in boxes.items():
            images = [crop_image(args.reference / f"reference_{view}.png", view, box)]
            ref = tensor(images[0])
            for name in ("before", "after"):
                im = crop_image(args.frames / f"{name}_{view}.png", view, box)
                images.append(im)
                rows.append(dict(region=region, candidate=name,
                                 lpips_alex=float(net(ref, tensor(im)).item())))
            width, height = images[0].size
            sheet = Image.new("RGB", (width * 3, height + 30), "white")
            draw = ImageDraw.Draw(sheet)
            for i, (label, im) in enumerate(zip(("Reference", "Before", "After"), images)):
                sheet.paste(im, (i * width, 30))
                draw.text((i * width + 10, 8), label, fill="black")
            sheet.save(args.output / f"{region}.png")
    report = dict(protocol="LPIPS Alex v0.1; fixed 1536px review cameras, declared crops, no resize or alignment. GT evaluator only.",
                  frames=str(args.frames.resolve()), reference=str(args.reference.resolve()),
                  crops=boxes, rows=rows)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
