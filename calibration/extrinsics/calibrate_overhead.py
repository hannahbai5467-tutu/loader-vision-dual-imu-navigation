"""Fixed overhead pinhole camera extrinsics. Units: meters, pixels, radians.

WORLD: mean of four marker centers is origin; X from ID0 to ID1;
Y toward the ID0/ID1 side of the quadrilateral; Z up.
Marker corners are canonical TL,TR,BR,BL. All printed tops face the same
direction; common marker yaw is estimated from undistorted observations.
OpenCV CAMERA: X right, Y down, Z forward. Pc = R_world_to_camera Pw + t.
The homography consumes UNDISTORTED pixels with P=K, never raw pixels.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from generate_floor_markers import dictionary

ROOT = Path(__file__).resolve().parent
CONVENTIONS = __doc__



# User-confirmed center distances, meters: 01,12,23,30,02,13.
SITE_DISTANCES_M = np.array([1.95, 1.89, 1.87, 1.83, 2.638, 2.662])
PAIRS = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]


def fit_layout(distances):
    """Equal-weight least squares of six tape measurements, using only NumPy.

    Fix translation/rotation gauge with P0=(0,0), P1=(x,0), others below.
    Six measured distances overdetermine a planar quadrilateral by one value.
    Keep and report residuals instead of pretending measurements are exact.
    """
    target = np.asarray(distances, dtype=float)
    if target.shape != (6,) or not np.isfinite(target).all() or min(target) <= 0:
        raise ValueError('Need six finite positive center distances')

    def unpack(v):
        return np.array([[0., 0.], [v[0], 0.], [v[1], v[2]], [v[3], v[4]]])

    def residual(v):
        xy = unpack(v)
        return np.array([np.linalg.norm(xy[i]-xy[j]) for i,j in PAIRS]) - target

    v = np.array([target[0], target[0], -target[1], 0., -target[3]])
    damping = 1e-4
    for _ in range(200):
        r = residual(v)
        J = np.column_stack([(residual(v + np.eye(5)[k]*1e-6)-r)/1e-6 for k in range(5)])
        step = np.linalg.solve(J.T @ J + damping*np.eye(5), -J.T @ r)
        trial = v + step
        if np.linalg.norm(residual(trial)) < np.linalg.norm(r):
            v = trial
            damping = max(damping/3, 1e-12)
            if np.linalg.norm(step) < 1e-11:
                break
        else:
            damping *= 10
    xy = unpack(v)
    edges = np.roll(xy, -1, axis=0)-xy
    turns = edges[:, 0]*np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1]*np.roll(edges, -1, axis=0)[:, 0]
    errors = residual(v)
    if v[0] <= 0 or v[2] >= 0 or v[4] >= 0 or not np.all(turns < -1e-5):
        raise ValueError('Layout must be convex, in clockwise ID order')
    if max(abs(errors)) > .02:
        raise ValueError('Center distances disagree by more than 20 mm; recheck measurements')
    return xy - xy.mean(axis=0), errors


def estimate_marker_yaw(image, centers, K, distortion):
    """Four center correspondences give an initial metric plane mapping.

    Use diagonal intersections (not average image corners) for projected centers.
    Shared marker yaw need not align with the measured ID0->ID1 baseline.
    """
    und = cv2.undistortPoints(image.reshape(-1, 1, 2), K, distortion, P=K).reshape(4, 4, 2)
    projected_centers = []
    for c in und:
        h = np.c_[c, np.ones(4)]
        center = np.cross(np.cross(h[0], h[2]), np.cross(h[1], h[3]))
        if abs(center[2]) < 1e-10:
            raise ValueError('Degenerate marker diagonals')
        projected_centers.append(center[:2]/center[2])
    H, _ = cv2.findHomography(np.array(projected_centers), centers, 0)
    if H is None:
        raise ValueError('Cannot initialize ground plane')
    mapped = cv2.perspectiveTransform(und.reshape(-1, 1, 2), H).reshape(4, 4, 2)
    directions = np.concatenate([mapped[:, 1]-mapped[:, 0], mapped[:, 2]-mapped[:, 3]])
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    mean = directions.mean(axis=0)
    if np.linalg.norm(mean) < .98:
        raise ValueError('Marker orientations disagree; all tops must face the same direction')
    return float(np.arctan2(mean[1], mean[0]))


def load_intrinsics(path):
    """Read existing workspace keys without pickle; do not guess missing image size."""
    with np.load(path, allow_pickle=False) as d:
        K = np.asarray(d['camera_matrix'], dtype=float)
        distortion = np.asarray(d['dist_coeffs'], dtype=float).reshape(-1)
        size = (int(d['image_width']), int(d['image_height']))
        if 'camera_model' in d and str(d['camera_model']) != 'pinhole':
            raise ValueError('Only pinhole intrinsics are supported')
    if (K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0
            or K[1, 1] <= 0 or not np.allclose(K[2], [0, 0, 1])
            or distortion.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(distortion).all() or min(size) <= 0):
        raise ValueError('Invalid camera matrix, distortion or calibration image size')
    return K, distortion, size


def object_points(centers, side, yaw=0.0):
    """Four known black-square corners per marker, in detector canonical order."""
    offsets = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * side / 2
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                         [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    offsets = offsets @ rotation.T
    return np.concatenate([np.r_[xy, 0][None, :] + offsets for xy in centers])


def pixel_to_ground(pixels, K, distortion, H):
    """Raw image pixel(s) -> WORLD XY on Z=0 ONLY; elevated objects are invalid."""
    points = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(points, K, distortion, P=K)
    homogeneous = np.c_[undistorted.reshape(-1, 2), np.ones(len(points))] @ H.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-10):
        raise ValueError('Pixel ray is parallel to the ground plane')
    return homogeneous[:, :2] / homogeneous[:, 2:]


def solve(obj, image, K, distortion, max_rms=2.0, max_corner=5.0):
    """Evaluate both IPPE plane poses, refine all 16 points, reject bad fits.

    Strict all-corner acceptance avoids silently calibrating with a wrong marker
    layout. IPPE solves the complete plane, not the four-point IPPE_SQUARE case.
    """
    result = cv2.solvePnPGeneric(obj, image, K, distortion, flags=cv2.SOLVEPNP_IPPE)
    if not result[0]:
        raise ValueError('IPPE failed')
    candidates = []
    for r, t in zip(result[1], result[2]):
        r, t = r.copy(), t.copy()
        if hasattr(cv2, 'solvePnPRefineLM'):
            r, t = cv2.solvePnPRefineLM(obj, image, K, distortion, r, t)
        else:
            ok, r, t = cv2.solvePnP(obj, image, K, distortion, r, t, True,
                                     flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
        R = cv2.Rodrigues(r)[0]
        camera_center = -R.T @ t
        depths = (obj @ R.T + t.reshape(1, 3))[:, 2]
        projected = cv2.projectPoints(obj, r, t, K, distortion)[0].reshape(-1, 2)
        errors = np.linalg.norm(projected - image.reshape(-1, 2), axis=1)
        if np.all(depths > 0) and camera_center[2, 0] > 0 and np.isfinite(errors).all():
            candidates.append((float(np.sqrt(np.mean(errors ** 2))), r, t, R, errors))
    if not candidates:
        raise ValueError('No physically valid overhead pose (positive depth / camera Z)')
    rms, r, t, R, errors = min(candidates, key=lambda v: v[0])
    if rms > max_rms or errors.max() > max_corner:
        raise ValueError(f'Bad reprojection: RMS {rms:.3f}, max {errors.max():.3f} px')
    # A distorted image has no single exact plane homography. Fit all 16
    # UNDISTORTED corner pixels and retain this domain explicitly in metadata.
    und = cv2.undistortPoints(image.reshape(-1, 1, 2), K, distortion, P=K)
    H, _ = cv2.findHomography(und.reshape(-1, 2), obj[:, :2], method=0)
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H) > 1e12:
        raise ValueError('Degenerate homography')
    Twc = np.eye(4)
    Twc[:3, :3], Twc[:3, 3] = R, t.ravel()
    Tcw = np.linalg.inv(Twc)
    return dict(rvec=r, tvec=t, R_world_to_camera=R, t_world_to_camera=t,
                R_camera_to_world=R.T, t_camera_to_world=Tcw[:3, 3],
                T_world_to_camera=Twc, T_camera_to_world=Tcw,
                H_undistorted_pixel_to_world_xy=H,
                H_world_xy_to_undistorted_pixel=np.linalg.inv(H),
                reprojection_rms_px=rms, reprojection_max_px=float(errors.max()),
                per_corner_errors_px=errors, observed_raw_pixels=image,
                object_corners_world=obj)


def save_result(result, args, K, distortion, size, centers):
    """Save matching JSON / NPZ, with no pickle objects and unique timestamp names."""
    timestamp = datetime.now(timezone.utc)
    data = dict(result, camera_matrix=K, dist_coeffs=distortion,
                image_width=size[0], image_height=size[1], camera_model='pinhole',
                camera_index=args.camera, intrinsics_source=str(args.intrinsics.resolve()),
                dictionary=args.dictionary, marker_ids=args.ids, marker_size_m=args.marker_size,
                marker_centers_world=np.c_[centers, np.zeros(4)], border_bits=1,
                field_width_m=args.field_width, field_length_m=args.field_length,
                timestamp_utc=timestamp.isoformat(), conventions=CONVENTIONS,
                homography_input='undistortPoints(raw_pixels,K,dist_coeffs,P=K)',
                opencv_version=cv2.__version__, max_rms_px=args.max_rms,
                max_corner_px=args.max_corner)
    data.update(getattr(args, 'layout_metadata', {}))
    data['camera_backend_requested'] = getattr(args, 'backend', 'unspecified')
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.output / ('extrinsics_' + timestamp.strftime('%Y%m%dT%H%M%S_%fZ'))
    np.savez_compressed(str(base) + '.npz', **data)
    serial = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in data.items()}
    Path(str(base) + '.json').write_text(json.dumps(serial, indent=2, allow_nan=False), encoding='utf-8')
    print('Saved:', base)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    default_intrinsics = ROOT / 'camera_calibration.npz'
    if not default_intrinsics.exists():
        default_intrinsics = ROOT.parent / 'camera_calibration.npz'
    p.add_argument('--intrinsics', type=Path, default=default_intrinsics)
    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--backend', choices=['msmf','dshow','v4l2','any'],
                   default='msmf' if sys.platform == 'win32' else 'v4l2' if sys.platform.startswith('linux') else 'any')
    p.add_argument('--fourcc', default='native', help='native (default), MJPG or YUY2')
    p.add_argument('--skip-camera-settings', action='store_true', help='Skip format and resolution setters')
    p.add_argument('--camera-settings', action='store_true', help='Open driver property dialog (DirectShow only)')
    p.add_argument('--zoom', type=float, help='Explicit driver zoom value; units/support are device-specific')
    p.add_argument('--preview-only', action='store_true', help='Preview camera at native size; no calibration or saving')
    p.add_argument('--width', type=int, help='Requested image width; default intrinsics size')
    p.add_argument('--height', type=int, help='Requested image height; default intrinsics size')
    # User-confirmed marker size and site distances are the default layout.
    p.add_argument('--marker-size', type=float, default=0.1, help='Measured black side in meters; default 0.1 m (100 mm)')
    p.add_argument('--field-width', type=float, help='Center-to-center X span, meters')
    p.add_argument('--field-length', type=float, help='Center-to-center Y span, meters')
    p.add_argument('--ids', nargs=4, type=int, default=[0, 1, 2, 3], help='Clockwise layout order: upper left, upper right, lower right, lower left')
    p.add_argument('--centers', nargs=8, type=float, metavar='XY', help='Optional x0 y0 ... x3 y3 clockwise in a right-handed XY frame, meters')
    p.add_argument('--distances', nargs=6, type=float, default=SITE_DISTANCES_M.tolist(), help='Center meters: 01 12 23 30 02 13')
    p.add_argument('--layout-only', action='store_true', help='Print fitted layout without opening camera')
    p.add_argument('--dictionary', default='DICT_6X6_250')
    p.add_argument('--max-rms', type=float, default=2.0)
    p.add_argument('--max-corner', type=float, default=5.0)
    p.add_argument('--output', type=Path, default=ROOT / 'results')
    args = p.parse_args()
    if not np.isfinite([args.marker_size, args.max_rms, args.max_corner]).all() or min(args.marker_size, args.max_rms, args.max_corner) <= 0:
        p.error('Marker size and thresholds must be finite and positive')
    if args.centers is not None:
        centers = np.array(args.centers).reshape(4, 2)
        if not np.isfinite(centers).all():
            p.error('Nonfinite centers')
        centers -= centers.mean(axis=0)
        layout_mode = 'explicit_centers'
        layout_errors = np.zeros(6)
    elif args.field_width is not None or args.field_length is not None:
        if args.field_width is None or args.field_length is None:
            p.error('Supply both rectangle dimensions or neither')
        if not np.isfinite([args.field_width, args.field_length]).all() or min(args.field_width, args.field_length) <= args.marker_size:
            p.error('Invalid rectangle dimensions')
        w, l = args.field_width/2, args.field_length/2
        centers = np.array([[-w,l],[w,l],[w,-l],[-w,-l]])
        layout_mode = 'rectangle'
        layout_errors = np.zeros(6)
    else:
        centers, layout_errors = fit_layout(args.distances)
        layout_mode = 'six_distance_least_squares'
    edges = np.roll(centers, -1, axis=0) - centers
    turns = edges[:,0]*np.roll(edges, -1, axis=0)[:,1] - edges[:,1]*np.roll(edges, -1, axis=0)[:,0]
    if not np.all(turns < -1e-6) or min(np.linalg.norm(centers[i]-centers[j]) for i,j in PAIRS) <= args.marker_size:
        p.error('Centers must form a nondegenerate clockwise convex layout with separated markers')
    args.layout_metadata = dict(layout_mode=layout_mode,
        field_dimensions_definition='X/Y bounding spans of fitted marker centers',
        measured_center_distances_m=args.distances if layout_mode == 'six_distance_least_squares' else [],
        distance_pairs_index=PAIRS, layout_distance_residuals_m=layout_errors)
    args.field_width = float(np.ptp(centers[:,0]))
    args.field_length = float(np.ptp(centers[:,1]))
    print('Marker IDs:', args.ids, '| center XYZ (m):')
    print(np.c_[centers, np.zeros(4)])
    print('Layout distance residuals (fitted minus measured, mm):', layout_errors*1000)
    if max(abs(layout_errors)) > .005:
        print('WARNING: tape distances are inconsistent by over 5 mm; layout is approximate.')
    if args.layout_only:
        return
    d = dictionary(args.dictionary)
    if len(set(args.ids)) != 4 or min(args.ids) < 0 or max(args.ids) >= len(d.bytesList):
        p.error('IDs must be four distinct dictionary entries')
    K, distortion, size = load_intrinsics(args.intrinsics)
    requested = (args.width or size[0], args.height or size[1])
    if requested != size and not args.preview_only:
        p.error('Resolution must equal intrinsics resolution. Recalibrate intrinsics for another camera mode.')
    obj = object_points(centers, args.marker_size).astype(np.float64)
    a = cv2.aruco
    params = a.DetectorParameters() if hasattr(a, 'DetectorParameters') else a.DetectorParameters_create()
    params.cornerRefinementMethod = a.CORNER_REFINE_SUBPIX
    detector = a.ArucoDetector(d, params) if hasattr(a, 'ArucoDetector') else None
    backends = dict(msmf=cv2.CAP_MSMF, dshow=cv2.CAP_DSHOW, v4l2=cv2.CAP_V4L2, any=cv2.CAP_ANY)
    if args.fourcc != 'native' and len(args.fourcc) != 4:
        p.error('--fourcc must be native or a four-character code')
    print(f'Opening camera index={args.camera}, backend={args.backend} ...', flush=True)
    cap = cv2.VideoCapture(args.camera, backends[args.backend])
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open camera {args.camera} with {args.backend}; try another --backend or --camera')
    try:
        print('Opened backend:', cap.getBackendName(), flush=True)
        def report_camera(label):
            values = {name: cap.get(prop) for name,prop in [
                ('width',cv2.CAP_PROP_FRAME_WIDTH),('height',cv2.CAP_PROP_FRAME_HEIGHT),
                ('fps',cv2.CAP_PROP_FPS),('zoom',cv2.CAP_PROP_ZOOM)]}
            code = int(cap.get(cv2.CAP_PROP_FOURCC))
            values['fourcc'] = ''.join(chr((code >> (8*i)) & 255) for i in range(4))
            print(label, values, flush=True)
        report_camera('Initial camera properties:')
        if args.camera_settings:
            if args.backend != 'dshow':
                raise ValueError('--camera-settings requires --backend dshow')
            print('Opening driver properties; check Zoom / Pan / Tilt. Close dialog to continue.', flush=True)
            print('Dialog request accepted:', cap.set(cv2.CAP_PROP_SETTINGS, 0), flush=True)
        if args.zoom is not None:
            if not np.isfinite(args.zoom):
                raise ValueError('Zoom must be finite')
            print('Zoom request:', args.zoom, 'accepted:',cap.set(cv2.CAP_PROP_ZOOM,args.zoom), flush=True)
            print('Zoom readback:',cap.get(cv2.CAP_PROP_ZOOM), flush=True)
        configure = not args.preview_only or args.width is not None or args.height is not None or args.fourcc != 'native'
        if not args.skip_camera_settings and configure:
            if args.fourcc != 'native':
                print('Setting FOURCC:', args.fourcc, flush=True)
                print('Accepted:', cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc)), flush=True)
            for name, prop, value in [('width',cv2.CAP_PROP_FRAME_WIDTH,requested[0]),
                                      ('height',cv2.CAP_PROP_FRAME_HEIGHT,requested[1])]:
                print(f'Setting {name}={value} ...', flush=True)
                print('Accepted:', cap.set(prop,value), flush=True)
        report_camera('Configured camera properties (zoom=0 may mean unsupported):')
        print('Reading frames ...', flush=True)
        if args.preview_only:
            preview = f'Camera {args.camera} / {args.backend} | q: quit'
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Camera read failed')
                h,w = frame.shape[:2]
                cv2.putText(frame,f'Camera {args.camera} | {args.backend} | {w}x{h} | PREVIEW ONLY',
                            (10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),2)
                cv2.imshow(preview,frame)
                if cv2.waitKey(1)&0xff == ord('q') or cv2.getWindowProperty(preview,cv2.WND_PROP_VISIBLE)<1:
                    break
            cap.release()
            cv2.destroyAllWindows()
            return
    except BaseException:
        cap.release()
        cv2.destroyAllWindows()
        raise
    result, clicked, status = None, None, 'Press c with all four markers visible'
    window = 'Overhead calibration | floor XY only'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def mouse(event, x, y, flags, userdata):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked = (x, y)

    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Camera read failed; no calibration saved')
            if (frame.shape[1], frame.shape[0]) != size:
                raise ValueError(f'Actual frame size differs from intrinsics {size}')
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detectMarkers(gray) if detector else a.detectMarkers(gray, d, parameters=params)
            found = {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}
            visible = ids is not None and all(np.count_nonzero(ids == i) == 1 for i in args.ids)
            image = np.concatenate([found[i] for i in args.ids]).astype(float) if visible else None
            # Any bad/missing detection invalidates a previously computed candidate.
            if result is not None:
                try:
                    if not visible:
                        raise ValueError('Missing/duplicate IDs; press c again')
                    proj = cv2.projectPoints(obj, result['rvec'], result['tvec'], K, distortion)[0].reshape(-1, 2)
                    e = np.linalg.norm(proj - image, axis=1)
                    if np.sqrt(np.mean(e**2)) > args.max_rms or e.max() > args.max_corner:
                        raise ValueError('Scene changed; press c again')
                except ValueError as exc:
                    result, status = None, str(exc)
            if ids is not None:
                a.drawDetectedMarkers(frame, corners, ids)
                for c in corners:
                    for j, xy in enumerate(c.reshape(4, 2)):
                        cv2.putText(frame, str(j), tuple(xy.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            lines = ['c: compute | s: save | q: quit | click: FLOOR XY',
                     f'RAW {frame.shape[1]}x{frame.shape[0]} | {args.backend} | no software crop',
                     'IDs visible: ' + ','.join(map(str, sorted(found))), status]
            if result is not None:
                lines.append(f"Candidate RMS {result['reprojection_rms_px']:.3f} / max {result['reprojection_max_px']:.3f} px")
                cv2.drawFrameAxes(frame, K, distortion, result['rvec'], result['tvec'], args.marker_size * 2)
                if clicked is not None:
                    xy = pixel_to_ground([clicked], K, distortion, result['H_undistorted_pixel_to_world_xy'])[0]
                    lines.append(f'FLOOR ONLY: X={xy[0]:.4f}, Y={xy[1]:.4f} m')
                    cv2.circle(frame, clicked, 5, (255, 0, 255), -1)
            for j, line in enumerate(lines):
                cv2.putText(frame, line, (12, 25 + j * 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xff
            if key == ord('q') or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord('c'):
                result = None
                try:
                    if not visible:
                        raise ValueError('Need all four unique configured IDs')
                    yaw = estimate_marker_yaw(image, centers, K, distortion)
                    obj = object_points(centers, args.marker_size, yaw).astype(np.float64)
                    result = solve(obj, image, K, distortion, args.max_rms, args.max_corner)
                    result['common_marker_yaw_rad'] = yaw
                    status = 'VALID candidate; s to save'
                    print(status, 'RMS:', result['reprojection_rms_px'])
                except (ValueError, cv2.error) as exc:
                    status = 'REJECTED: ' + str(exc).splitlines()[0]
                    print(status)
            elif key == ord('s'):
                if result is None or not visible:
                    status = 'SAVE REFUSED: compute valid candidate first'
                else:
                    save_result(result, args, K, distortion, size, centers)
                    status = 'Saved candidate; click known floor points to validate'
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit('Stopped by user. Last printed camera step shows where the driver was waiting.')
    except (ValueError, KeyError, OSError, RuntimeError, cv2.error) as exc:
        raise SystemExit(f'ERROR: {exc}')
