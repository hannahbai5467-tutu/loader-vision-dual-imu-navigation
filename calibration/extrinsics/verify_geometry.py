"""Meaningful synthetic regression checks; does not open a real camera."""
import tempfile
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import json

import cv2
import numpy as np
from calibrate_overhead import object_points, pixel_to_ground, solve, load_intrinsics, save_result
from generate_floor_markers import dictionary


def main():
    intrinsics = Path(__file__).resolve().parent / 'camera_calibration.npz'
    if not intrinsics.exists():
        intrinsics = intrinsics.parent.parent / 'camera_calibration.npz'
    K, dist, _ = load_intrinsics(intrinsics)
    centers = np.array([[-1., 1.5], [1., 1.5], [1., -1.5], [-1., -1.5]])
    obj = object_points(centers, .15)
    # Camera above ground, looking downward with slight tilt.
    R = cv2.Rodrigues(np.array([.08, -.04, .02]))[0] @ np.diag([1., -1., -1.])
    r = cv2.Rodrigues(R)[0]
    C = np.array([[.12], [-.1], [5.]])
    t = -R @ C
    img = cv2.projectPoints(obj, r, t, K, dist)[0].reshape(-1, 2)
    result = solve(obj, img, K, dist)
    np.testing.assert_allclose(result['R_world_to_camera'], R, atol=1e-7)
    np.testing.assert_allclose(result['t_camera_to_world'], C.ravel(), atol=1e-7)
    np.testing.assert_allclose(result['T_camera_to_world'] @ result['T_world_to_camera'], np.eye(4), atol=1e-9)
    checks = np.array([[0., 0., 0.], [.4, -.7, 0.], [-.6, .8, 0.]])
    pixels = cv2.projectPoints(checks, r, t, K, dist)[0]
    xy = pixel_to_ground(pixels, K, dist, result['H_undistorted_pixel_to_world_xy'])
    np.testing.assert_allclose(xy, checks[:, :2], atol=2e-5)
    bad = img.copy()
    bad[0] += [45, -30]
    try:
        solve(obj, bad, K, dist)
    except ValueError:
        pass
    else:
        raise AssertionError('Bad observation was accepted')
    # Actual printable assets must remain detectable in canonical corner order.
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as td:
        args = SimpleNamespace(output=Path(td), camera=0,
                               intrinsics=intrinsics,
                               dictionary='DICT_6X6_250', ids=[0, 1, 2, 3], marker_size=.15,
                               field_width=2., field_length=3., max_rms=2., max_corner=5.)
        save_result(result, args, K, dist, (1280, 720), centers)
        saved = next(Path(td).glob('extrinsics_*.npz'))
        with np.load(saved, allow_pickle=False) as data:
            np.testing.assert_allclose(data['T_camera_to_world'], result['T_camera_to_world'])
            assert all(data[k].dtype != object for k in data.files)
        metadata = json.loads(saved.with_suffix('.json').read_text(encoding='utf-8'))
        assert metadata['marker_ids'] == [0, 1, 2, 3]
        subprocess.run([sys.executable, str(Path(__file__).parent / 'generate_floor_markers.py'),
                        '--side-mm', '100', '--output', td], check=True)
        a = cv2.aruco
        d = dictionary('DICT_6X6_250')
        for marker_id in range(4):
            # imread on some Windows builds cannot open Chinese paths.
            image = cv2.imdecode(np.frombuffer((Path(td) / f'DICT_6X6_250_id{marker_id}.png').read_bytes(), dtype=np.uint8), 0)
            if hasattr(a, 'ArucoDetector'):
                corners, ids, _ = a.ArucoDetector(d).detectMarkers(image)
            else:
                corners, ids, _ = a.detectMarkers(image, d)
            assert ids is not None and ids.ravel().tolist() == [marker_id]
            c = corners[0].reshape(4, 2)
            assert c[0, 0] < c[1, 0] and c[0, 1] < c[3, 1]
        assert (Path(td) / 'print_layout.pdf').stat().st_size > 1000
    print('PASS: distorted PnP, inverse transforms, floor XY, rejection, NPZ/JSON, printable IDs/corner order')


if __name__ == '__main__':
    main()
