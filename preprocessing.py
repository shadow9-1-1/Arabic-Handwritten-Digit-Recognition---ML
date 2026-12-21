"""Fixed pixel transforms shared by the notebook and single-digit prediction."""

import numpy as np
from PIL import Image, ImageOps

SIZE = 28
INK_SIZE = 20
CENTER = 13  # MADBase ink centroid, in zero-based pixel coordinates


def read_grayscale(path):
    """Apply camera orientation and place transparent PNG strokes on white paper."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            paper = Image.new("RGBA", image.size, "white")
            image = Image.alpha_composite(paper, rgba)
        return np.asarray(image.convert("L"))


def dark_on_light(images):
    """Use the median border of each grayscale image to infer paper polarity."""
    if images.ndim != 3 or images.dtype != np.uint8 or min(images.shape) == 0:
        raise ValueError("Expected a nonempty batch of uint8 grayscale images.")
    edges = np.concatenate((images[:, 0], images[:, -1],
                            images[:, 1:-1, 0], images[:, 1:-1, -1]), axis=1)
    dark_paper = np.median(edges, axis=1) < 128
    result = images.copy()
    result[dark_paper] = 255 - result[dark_paper]
    return result


def normalize_images(images):
    """Map white paper to 0 and black ink to 1 without fitting a scaler."""
    if images.shape[1:] != (SIZE, SIZE):
        raise ValueError("Expected grayscale images on a 28 by 28 canvas.")
    paper = dark_on_light(images)
    if np.any(np.ptp(paper, axis=(1, 2)) == 0):
        raise ValueError("Blank image: supply a single visible handwritten digit.")
    return (255 - paper).astype(np.float32) / 255.0


def flatten_images(images):
    """Read pixels left to right, row by row, preserving the batch dimension."""
    if images.ndim != 3 or images.shape[1:] != (SIZE, SIZE):
        raise ValueError("Expected an array of shape (N, 28, 28).")
    return images.reshape(len(images), SIZE * SIZE)


def fit_digit(gray):
    """Place a single, isolated digit on a MADBase-sized grayscale canvas."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size == 0:
        raise ValueError("Expected one nonempty uint8 grayscale image.")
    if gray.shape == (SIZE, SIZE):
        # Native crops are already aligned. normalize_images handles polarity.
        return gray

    paper = dark_on_light(gray[None])[0].astype(np.float32)
    h, w = paper.shape
    # Estimate gradual shading from the four corners of an otherwise plain page.
    k = max(1, min(h, w) // 12)
    corners = np.array([[np.median(row[:, :k]), np.median(row[:, -k:])]
                        for row in (paper[:k], paper[-k:])])
    background = np.asarray(Image.fromarray(corners).resize((w, h), Image.Resampling.BILINEAR))
    strength = np.maximum(background - paper, 0)
    peak = strength.max()
    if peak < 16:
        raise ValueError("No clear digit found. Check the contrast and lighting.")

    # Threshold only for the bounding box. Preserve grayscale stroke edges.
    ys, xs = np.nonzero(strength >= 0.35 * peak)
    crop = strength[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    crop = np.rint(crop * (255.0 / peak)).clip(0, 255).astype(np.uint8)
    scale = INK_SIZE / max(crop.shape)
    height, width = (max(1, round(s * scale)) for s in crop.shape)
    patch = Image.fromarray(crop).resize((width, height), Image.Resampling.LANCZOS)
    pixels = np.asarray(patch)
    if not pixels.any():
        raise ValueError("The mark is too faint after resizing. Use a closer crop.")

    # Shift the ink centroid toward the training center without clipping the box.
    def offset(weights):
        center = np.average(np.arange(len(weights)), weights=weights)
        return int(np.clip(round(CENTER - center), 0, SIZE - len(weights)))

    left = offset(pixels.sum(axis=0))
    top = offset(pixels.sum(axis=1))
    canvas = np.full((SIZE, SIZE), 255, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = 255 - pixels
    return canvas


def preprocess_image(path):
    """Return a (1, 784) float32 feature matrix for a single PNG or JPG."""
    gray = read_grayscale(path)
    canvas = fit_digit(gray)
    return flatten_images(normalize_images(canvas[None]))
