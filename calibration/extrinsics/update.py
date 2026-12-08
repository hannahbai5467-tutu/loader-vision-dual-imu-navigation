from pathlib import Path
p = Path(__file__).parent / 'calibrate_overhead.py'
s = p.read_text(encoding='utf-8')
s = s.replace('WORLD: rectangle center is origin; X across width; Y along length; Z up.',
'''WORLD: mean of four marker centers is origin; X from ID0 to ID1;
Y toward the ID0/ID1 side of the quadrilateral; Z up.''')
s = s.replace('Marker canonical top points +Y: corner order TL,TR,BR,BL seen from above.',
'''Marker corners are canonical TL,TR,BR,BL. All printed tops face the same
direction; common marker yaw is estimated from undistorted observations.''')
at = s.index('\ndef load_intrinsics')
extra = '''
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

'''
s = s[:at]+ '\n'+extra+s[at:]
s = s.replace('def object_points(centers, side):', 'def object_points(centers, side, yaw=0.0):')
s = s.replace('    return np.concatenate([np.r_[xy, 0][None, :] + offsets for xy in centers])',
'''    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                         [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    offsets = offsets @ rotation.T
    return np.concatenate([np.r_[xy, 0][None, :] + offsets for xy in centers])''')
s = s.replace("p.add_argument('--field-width', type=float, required=True,", "p.add_argument('--field-width', type=float,")
s = s.replace("p.add_argument('--field-length', type=float, required=True,", "p.add_argument('--field-length', type=float,")
s = s.replace("    p.add_argument('--dictionary', default='DICT_6X6_250')", "    p.add_argument('--distances', nargs=6, type=float, default=SITE_DISTANCES_M.tolist(), help='Center meters: 01 12 23 30 02 13')\n    p.add_argument('--layout-only', action='store_true', help='Print fitted layout without opening camera')\n    p.add_argument('--dictionary', default='DICT_6X6_250')")
start = s.index('    measurements = [args.marker_size')
end = s.index('    d = dictionary(args.dictionary)', start)
s = s[:start]+'''    if not np.isfinite([args.marker_size, args.max_rms, args.max_corner]).all() or min(args.marker_size, args.max_rms, args.max_corner) <= 0:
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
    args.layout_metadata = dict(layout_mode=layout_mode,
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
''' + s[end:]
s=s.replace('    args.output.mkdir(parents=True, exist_ok=True)', "    data.update(getattr(args, 'layout_metadata', {}))\n    args.output.mkdir(parents=True, exist_ok=True)")
s=s.replace('                    result = solve(obj, image, K, distortion, args.max_rms, args.max_corner)',
'''                    yaw = estimate_marker_yaw(image, centers, K, distortion)
                    obj = object_points(centers, args.marker_size, yaw).astype(np.float64)
                    result = solve(obj, image, K, distortion, args.max_rms, args.max_corner)
                    result['common_marker_yaw_rad'] = yaw''')
p.write_text(s,encoding='utf-8')
