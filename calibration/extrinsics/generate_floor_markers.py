"""Generate printable ArUco PNGs and a physical-size, labeled multipage PDF.

All dimensions describe the OUTER black square, including its black border.
PDF creation uses Pillow; each page contains one marker to avoid A4 scaling.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def dictionary(name):
    """Support old and new OpenCV ArUco dictionary APIs."""
    a = getattr(cv2, 'aruco', None)
    if a is None or not name.startswith('DICT_') or not hasattr(a, name):
        raise ValueError('Unknown dictionary / missing cv2.aruco: ' + name)
    getter = getattr(a, 'getPredefinedDictionary', None) or a.Dictionary_get
    return getter(getattr(a, name))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--side-mm', type=float, default=100.0, help='Desired BLACK square side, mm; default 100')
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--margin-mm', type=float, help='White margin per side; default max(10mm, 1.2 modules)')
    p.add_argument('--dictionary', default='DICT_6X6_250')
    p.add_argument('--ids', type=int, nargs=4, default=[0, 1, 2, 3])
    p.add_argument('--output', type=Path, default=Path(__file__).parent / 'print_markers')
    args = p.parse_args()
    d = dictionary(args.dictionary)
    if args.margin_mm is None:
        args.margin_mm = max(10., args.side_mm * 1.2 / (d.markerSize + 2))
    if (not np.isfinite([args.side_mm, args.margin_mm]).all() or args.side_mm <= 0
            or args.dpi < 72 or args.margin_mm <= 0 or len(set(args.ids)) != 4
            or min(args.ids) < 0 or max(args.ids) >= len(d.bytesList)):
        p.error('Invalid dimensions, DPI, margin or IDs')
    # At least one module of white background is needed for reliable detection.
    if args.margin_mm < args.side_mm / (d.markerSize + 2):
        p.error('Quiet margin must be at least one module: side_mm/(markerSize+2)')
    side = round(args.side_mm * args.dpi / 25.4)
    margin = round(args.margin_mm * args.dpi / 25.4)
    modules = d.markerSize + 2
    if side < modules * 8:
        p.error('Resolution too small: need at least 8 pixels/module')
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [args.output / f'{args.dictionary}_id{i}.png' for i in args.ids]
    pdf = args.output / 'print_layout.pdf'
    if any(x.exists() for x in paths + [pdf, args.output / 'manifest.json']):
        p.error('Output files exist; select a fresh --output directory')
    pages = []
    for marker_id, path in zip(args.ids, paths):
        # Generate on an exact module grid, then nearest-neighbor resize.
        if hasattr(cv2.aruco, 'generateImageMarker'):
            marker = cv2.aruco.generateImageMarker(d, marker_id, modules * 32)
        else:
            marker = cv2.aruco.drawMarker(d, marker_id, modules * 32)
        marker = cv2.resize(marker, (side, side), interpolation=cv2.INTER_NEAREST)
        tile = Image.fromarray(np.pad(marker, margin, constant_values=255))
        tile.save(path, dpi=(args.dpi, args.dpi))
        # A4 or larger page; printing MUST use actual size rather than fit-to-page.
        w = max(round(210 * args.dpi / 25.4), tile.width + 2 * margin)
        h = max(round(297 * args.dpi / 25.4), tile.height + 4 * margin + 100)
        page = Image.new('RGB', (w, h), 'white')
        x, y = (w - tile.width) // 2, (h - tile.height) // 2
        page.paste(tile, (x, y))
        draw = ImageDraw.Draw(page)
        draw.text((margin, 30), f'{args.dictionary} | ID {marker_id} | black side {args.side_mm:g} mm', fill='black')
        draw.text((margin, 55), 'PRINT 100% / ACTUAL SIZE. Measure black square after printing.', fill='black')
        draw.text((x, y - 30), 'LOCAL TOP -> WORLD +Y (same direction for all four)', fill='black')
        pages.append(page)
    pages[0].save(pdf, save_all=True, append_images=pages[1:], resolution=args.dpi)
    manifest = vars(args).copy()
    manifest.update(output=str(args.output.resolve()), black_pixels=side,
                    raster_black_side_mm=side * 25.4 / args.dpi,
                    border_bits=1, local_top_world='+Y', print_scale='100% actual size')
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Saved:', args.output.resolve())
    print('Print PDF at ACTUAL SIZE; measure black side; use measured meters for calibration.')


if __name__ == '__main__':
    main()
