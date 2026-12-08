"""Generate separate ArUco marker PNGs without replacing existing files."""

import argparse
from pathlib import Path

try:
    import cv2
except ImportError as exc:
    raise SystemExit(
        "OpenCV is required. Use an environment with opencv-contrib-python "
        "and cv2.aruco.generateImageMarker available."
    ) from exc


DICTIONARY_NAME = "DICT_4X4_50"
BLACK_OUTER_PIXELS = 1200
WHITE_MARGIN_PIXELS = 200
MARKER_FILES = (
    (0, "marker_id0_vehicle.png"),
    (1, "marker_id1_bucket.png"),
    (10, "marker_id10_world_reference.png"),
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "markers"


def generate_markers(output_dir):
    """Save ID 0, 1 and 10 images; refuse the batch if any target exists."""
    aruco = getattr(cv2, "aruco", None)
    required = (DICTIONARY_NAME, "getPredefinedDictionary", "generateImageMarker")
    if aruco is None or any(not hasattr(aruco, name) for name in required):
        raise RuntimeError(
            "This OpenCV environment lacks the required ArUco APIs. "
            "Use opencv-contrib-python with cv2.aruco.generateImageMarker."
        )

    output_dir = Path(output_dir).expanduser().resolve()
    targets = [(marker_id, output_dir / name) for marker_id, name in MARKER_FILES]
    existing = [str(path) for _, path in targets if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing marker files: " + ", ".join(existing)
        )

    dictionary = aruco.getPredefinedDictionary(getattr(aruco, DICTIONARY_NAME))
    encoded_images = []
    for marker_id, path in targets:
        marker = aruco.generateImageMarker(
            dictionary, marker_id, BLACK_OUTER_PIXELS, borderBits=1
        )
        image = cv2.copyMakeBorder(
            marker,
            WHITE_MARGIN_PIXELS,
            WHITE_MARGIN_PIXELS,
            WHITE_MARGIN_PIXELS,
            WHITE_MARGIN_PIXELS,
            cv2.BORDER_CONSTANT,
            value=255,
        )
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise RuntimeError(f"Could not encode PNG for marker ID {marker_id}.")
        encoded_images.append((marker_id, path, png.tobytes(), image.shape))

    output_dir.mkdir(parents=True, exist_ok=True)
    for marker_id, path, png_bytes, shape in encoded_images:
        # Exclusive creation also protects an existing file if it appears after preflight.
        with path.open("xb") as stream:
            stream.write(png_bytes)
        print(
            f"ID={marker_id} dictionary={DICTIONARY_NAME} saved={path} "
            f"image={shape[1]}x{shape[0]} pixels "
            f"black_outer={BLACK_OUTER_PIXELS}x{BLACK_OUTER_PIXELS} pixels"
        )

    print(
        "Print each marker so the BLACK OUTER edge measures exactly 47 mm. "
        "The white margin is NOT included. Pixel dimensions do not guarantee "
        "the physical print size; measure the printed black outer edge."
    )
    return [path for _, path in targets]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the three PNG files (default: markers beside this script).",
    )
    args = parser.parse_args()
    try:
        generate_markers(args.output_dir)
    except (OSError, RuntimeError, cv2.error) as exc:
        parser.exit(1, f"Marker generation failed: {exc}\n")


if __name__ == "__main__":
    main()
