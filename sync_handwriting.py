"""Download complete submissions from the handwriting site into external_test."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image, ImageDraw

import collect

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "data" / "collector.json"


class NoRedirect(HTTPRedirectHandler):
    # The private header belongs only to the configured site.
    def redirect_request(self, *args, **kwargs):
        return None


def fetch():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    url = config["url"]
    if url != "https://bi-khattak-digits-253.shadow-6431.chatgpt.site":
        raise ValueError("Unexpected collection site in data/collector.json")
    req = Request(url + "/api/export", headers={"X-Project-Key": config["export"]})
    with build_opener(NoRedirect).open(req, timeout=25) as response:
        submissions = json.load(response)
    if not isinstance(submissions, list):
        raise ValueError("Expected a list of submitted sets")
    return submissions


def render(lines):
    """Reproduce the 512px canvas without its guide dots, border or prompt."""
    image = Image.new("L", (1024, 1024), 255)
    pen = ImageDraw.Draw(image)
    for line in lines:
        points = [(2 * x, 2 * y) for x, y in line]
        if len(points) > 1:
            pen.line(points, fill=0, width=32, joint="curve")
        for x, y in (points[0], points[-1]):
            pen.ellipse((x - 16, y - 16, x + 15, y + 15), fill=0)
    return image.resize((512, 512), Image.Resampling.LANCZOS)


def sync(submissions):
    rows, writers, seen = collect.inspect()
    for entry in submissions:
        seq = entry["seq"]
        if type(seq) is not int or seq < 1 or len(entry["digits"]) != 10:
            raise ValueError("Invalid submission. Check the site export.")
        writer = f"S{seq:03d}"
        if writer in writers:
            continue
        samples = [render(lines) for lines in entry["digits"]]
        collect.review(samples, writer)
        try:
            collect.save(samples, writer, rows, seen.copy())
        except ValueError as exc:
            print(f"Skipped {writer} for manual review: {exc}")
            continue
        rows, writers, seen = collect.inspect()
    return len([writer for writer in writers if writer.startswith("S")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Check every minute for up to 24 hours or five sets.")
    args = parser.parse_args()
    end = time.monotonic() + 86400
    while True:
        try:
            count = sync(fetch())
            if count >= 5:
                print("Check collection/reviews and verify five different people contributed.")
                break
        except (OSError, ValueError) as exc:
            if not args.watch:
                raise SystemExit(f"Could not sync: {exc}") from exc
            print("Could not sync. Will retry.", exc)
        if not args.watch or time.monotonic() >= end:
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
