"""Prepare MADBase from the original AUC archives. Run with python dataset.py."""

import hashlib
import re
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BASE_URL = "https://datacenter.aucegypt.edu/shazeem/Files/"
ARCHIVES = {
    "Training": "ae2d5bcd658320eaf054de1ba46aac187a0470830d685258a0a2b0659c8d2eb8",
    "Testing": "a8294a266f1843b4c659291dfda6e71620abbfcaec47e4313024c691eb494b1d",
}


def get_archive(part):
    path = DATA / "raw" / f"MAHDBase_{part}Set.rar"
    if path.exists():
        content = path.read_bytes()
    else:
        print(f"Downloading {path.name} ...")
        with urlopen(BASE_URL + path.name, timeout=90) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != ARCHIVES[part]:
        raise ValueError(f"Unexpected archive checksum for {path.name}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def read_archive(part):
    """Read filenames and BMPs in archive order without extracting 70,000 files."""
    tar = shutil.which("bsdtar") or shutil.which("tar")
    if not tar or b"bsdtar" not in subprocess.check_output([tar, "--version"]):
        raise RuntimeError("Install bsdtar (libarchive-tools) to read the AUC .rar files.")
    path = get_archive(part)
    names = subprocess.check_output([tar, "-tf", path, "*.bmp"], text=True).splitlines()
    pattern = re.compile(r"writer(\d+)_pass(\d+)_digit(\d)\.bmp$")
    records = [tuple(map(int, pattern.search(name).groups())) for name in names]
    writers = range(1, 601) if part == "Training" else range(601, 701)
    expected = [(w, p, d) for w in writers for p in range(1, 11) for d in range(10)]
    if sorted(records) != expected:
        raise ValueError(f"Missing or repeated writer, pass or digit in {part}")

    raw = subprocess.check_output([tar, "-xOf", path, "*.bmp"])
    # Both original archives use fixed-size, uncompressed grayscale BMP files.
    size = int.from_bytes(raw[2:6], "little")
    if len(raw) != len(names) * size:
        raise ValueError(f"Unexpected BMP lengths in {part}")
    images = np.empty((len(names), 28, 28), dtype=np.uint8)
    for i, name in enumerate(names):
        with Image.open(BytesIO(raw[i * size : (i + 1) * size])) as image:
            if image.size != (28, 28) or image.mode != "L":
                raise ValueError(f"Unexpected image format in {name}")
            images[i] = image
    if np.any(np.ptp(images, axis=(1, 2)) == 0):
        raise ValueError(f"Blank image found in {part}")
    writer_ids, _, labels = np.array(records, dtype=np.int16).T
    return images, labels, writer_ids


def save_split(name, images, labels, writers):
    print(f"{name}: {len(images)} images, {len(np.unique(writers))} writers,"
          f" counts for 0-9: {np.bincount(labels).tolist()}")
    np.savez_compressed(DATA / f"{name}.npz", images=images, labels=labels, writers=writers)


def load_split(name):
    """Return grayscale images, digit labels and anonymous writer IDs."""
    if name not in ("train", "validation", "test"):
        raise ValueError("Choose train, validation or test")
    with np.load(DATA / f"{name}.npz") as split:
        return split["images"], split["labels"], split["writers"]


def preview():
    import matplotlib.pyplot as plt

    images, labels, writers = load_split("train")
    # Each row shows the same writer across all ten digits.
    selected = np.random.default_rng(42).choice(np.unique(writers), 5, replace=False)
    fig, axes = plt.subplots(5, 10, figsize=(11, 5.6), layout="constrained")
    fig.suptitle("MADBase   /   Five training writers", fontsize=17, weight="bold")
    for row, writer in enumerate(selected):
        for digit, ax in enumerate(axes[row]):
            index = np.flatnonzero((writers == writer) & (labels == digit))[0]
            ax.imshow(images[index], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_color("#dbe3ed")
            if row == 0:
                ax.set_title(f"{digit}   {chr(0x660 + digit)}", color="#23538b", fontsize=14)
            if digit == 0:
                ax.set_ylabel(f"Writer {writer}", rotation=0, ha="right", va="center")
    output = ROOT / "results" / "madbase_samples.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def prepare():
    images, labels, writers = read_archive("Training")
    test = read_archive("Testing")
    # Keep the official test split intact. Only compare raw pixels for overlap.
    test_keys = {image.tobytes() for image in test[0]}
    print(f"Repeated test rows retained: {len(test[0]) - len(test_keys)}")
    seen = {}
    keep = np.zeros(len(images), dtype=bool)
    for i, image in enumerate(images):
        key = image.tobytes()
        if key in seen:
            if seen[key] != labels[i]:
                raise ValueError(f"Conflicting labels for training image {i}")
            continue
        seen[key] = labels[i]
        keep[i] = key not in test_keys
    print(f"Repeated training rows removed: {len(images) - len(seen)}")
    print(f"Distinct training images matching test pixels removed: {len(seen) - keep.sum()}")

    # Assign whole writers to validation so their other samples cannot leak into training.
    validation_ids = np.random.default_rng(42).choice(np.unique(writers), 100, replace=False)
    validation = np.isin(writers, validation_ids)
    for name, mask in [("train", keep & ~validation), ("validation", keep & validation)]:
        save_split(name, images[mask], labels[mask], writers[mask])
    save_split("test", *test)
    preview()


if __name__ == "__main__":
    prepare()
