"""Split one volunteer's two-row photograph and review it before saving."""

import argparse
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent
EXTERNAL = ROOT / "external_test"
IMAGES = EXTERNAL / "images"
LABELS = EXTERNAL / "labels.csv"
REVIEWS = ROOT / "collection" / "reviews"
FIELDS = ["filename", "label", "writer_id"]


def bands(projection, count):
    """Find the widest interior whitespace gaps between rows or digits."""
    occupied = np.flatnonzero(projection)
    gaps = np.diff(occupied)
    if np.count_nonzero(gaps >= 3) < count - 1:
        raise ValueError("Cannot separate the handwriting. Check spacing, shadows and rotation.")
    cuts = np.sort(np.argsort(gaps)[-(count - 1):] + 1)
    return [(int(b[0]), int(b[-1]) + 1) for b in np.split(occupied, cuts)]


def split_photo(path, rtl=False):
    with Image.open(path) as original:
        photo = ImageOps.exif_transpose(original).convert("RGB")
    # Estimate ink positions on a smaller copy. Keep the original pixels for evaluation.
    small = photo.convert("L")
    small.thumbnail((1200, 900))
    background = small.filter(ImageFilter.GaussianBlur(15))
    gray = np.asarray(small, dtype=np.int16)
    ink = (np.asarray(background) - gray > 35) & (gray < 170)
    sx, sy = photo.width / small.width, photo.height / small.height
    samples = []
    for top, bottom in bands(ink.sum(axis=1) >= 3, 2):
        row = ink[top:bottom]
        columns = bands(row.sum(axis=0) >= 2, 5)
        if rtl:
            columns.reverse()
        for left, right in columns:
            ys, xs = np.nonzero(row[:, left:right])
            if len(xs) < 10:
                raise ValueError("A crop has too little ink. Use a clearer photo.")
            t, b = top + int(ys.min()), top + int(ys.max()) + 1
            pad = max(3, round(max(right - left, b - t) * 0.14))
            box = (max(0, round((left - pad) * sx)), max(0, round((t - pad) * sy)),
                   min(photo.width, round((right + pad) * sx)), min(photo.height, round((b + pad) * sy)))
            crop = photo.crop(box)
            crop.info.clear()  # Exclude the camera metadata from submitted images.
            samples.append(crop)
    return samples


def review(samples, writer):
    sheet = Image.new("RGB", (1000, 536), "#eef4f1")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=22)
    draw.text((16, 14), f"{writer}    /    Check each digit against the label above it", "#183d35", font=font)
    for digit, sample in enumerate(samples):
        x, y = 10 + 198 * (digit % 5), 56 + 238 * (digit // 5)
        draw.text((x + 89, y), str(digit), "#006955", font=font, anchor="mt")
        tile = ImageOps.pad(sample, (188, 188), color="white")
        sheet.paste(tile, (x, y + 32))
    REVIEWS.mkdir(parents=True, exist_ok=True)
    preview = REVIEWS / f"{writer}.png"
    sheet.save(preview)
    print(f"Review all ten labels and check for clipped or extra marks: {preview}")
    return preview


def fingerprint(image):
    return hashlib.sha256(image.convert("RGB").tobytes()).digest()


def inspect():
    if not LABELS.exists() and not any(p for p in IMAGES.iterdir() if p.name != ".gitkeep"):
        with LABELS.open("x", encoding="utf-8", newline="") as file:
            csv.writer(file, lineterminator="\n").writerow(FIELDS)
    with LABELS.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Expected columns {FIELDS} in {LABELS}")
        rows = list(reader)
    counts = Counter()
    writers = set()
    seen = set()
    for row in rows:
        name, label, writer = (row[k] for k in FIELDS)
        if not writer or label not in set("0123456789") or Path(name).name != name:
            raise ValueError(f"Invalid label row: {row}")
        with Image.open(IMAGES / name) as image:
            key = fingerprint(image)
            low, high = image.convert("L").getextrema()
            if key in seen or low == high:
                raise ValueError(f"Duplicate or blank sample: {name}")
        seen.add(key)
        counts[int(label)] += 1
        writers.add(writer)
    print(f"{len(rows)}/50 samples, {len(writers)}/5 writer IDs")
    print("Samples per digit:", "  ".join(f"{d}={counts[d]}" for d in range(10)))
    if len(writers) >= 5 and min(counts[d] for d in range(10)) >= 5:
        print("Counts met. Confirm that the writers are distinct people and labels are correct.")
    return rows, writers, seen


def save(samples, writer, rows, seen):
    additions = []
    for digit, image in enumerate(samples):
        name = f"{writer}_{digit}.png"
        key = fingerprint(image)
        if key in seen or (IMAGES / name).exists():
            raise ValueError(f"Duplicate sample or existing file for {name}. Nothing saved.")
        seen.add(key)
        additions.append(dict(filename=name, label=digit, writer_id=writer))
    text = io.StringIO(newline="")
    output = csv.DictWriter(text, fieldnames=FIELDS, lineterminator="\n")
    output.writeheader()
    output.writerows(rows + additions)
    created = []
    temporary = LABELS.with_suffix(".csv.tmp")
    try:
        for row, image in zip(additions, samples):
            path = IMAGES / row["filename"]
            with path.open("xb") as file:
                created.append(path)
                image.save(file, "PNG")
        temporary.write_bytes(text.getvalue().encode("utf-8"))
        temporary.replace(LABELS)
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path, nargs="?", help="One photo per writer. Omit for counts.")
    parser.add_argument("--writer", type=int, choices=range(1, 100), metavar="NUMBER")
    parser.add_argument("--rtl", action="store_true", help="Use if each row starts on the right.")
    parser.add_argument("--preview", action="store_true", help="Only create the review sheet.")
    args = parser.parse_args()
    rows, writers, seen = inspect()
    if args.photo is None:
        return
    if not args.writer:
        parser.error("Give this person a unique number, e.g. --writer 1")
    writer = f"W{args.writer:02d}"
    if writer in writers:
        parser.error(f"{writer} already has samples. Use a new ID only for a different person.")
    samples = split_photo(args.photo, args.rtl)
    preview = review(samples, writer)
    if args.preview:
        return
    import webbrowser
    webbrowser.open(preview.as_uri())
    if input("All labels correct, one digit per crop, and a different real writer? Type YES to save: ").strip() == "YES":
        save(samples, writer, rows, seen)
        inspect()
    else:
        print("No samples saved.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
