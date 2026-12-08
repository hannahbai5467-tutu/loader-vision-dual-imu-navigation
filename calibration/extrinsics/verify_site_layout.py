"""Regression: fit six distances; estimate shared marker yaw; PnP and save."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import cv2
import numpy as np
from calibrate_overhead import (SITE_DISTANCES_M, PAIRS, fit_layout, object_points,
                               estimate_marker_yaw, solve, pixel_to_ground,
                               load_intrinsics, save_result)

root = Path(__file__).resolve().parent
centers, errors = fit_layout(SITE_DISTANCES_M)
assert np.max(np.abs(errors)) < .008
np.testing.assert_allclose(centers.mean(axis=0), 0, atol=1e-12)
assert centers[1, 0] > centers[0, 0]
assert abs(centers[1, 1]-centers[0, 1]) < 1e-12
exact = np.array([np.linalg.norm(centers[i]-centers[j]) for i,j in PAIRS])
recovered, residuals = fit_layout(exact)
np.testing.assert_allclose(recovered, centers, atol=1e-8)
assert max(abs(residuals)) < 1e-8
try:
    fit_layout([1.95,1.89,1.87,1.83,26.38,26.62])
except ValueError:
    pass
else:
    raise AssertionError('Unit error accepted')
K, distortion, size = load_intrinsics(root/'camera_calibration.npz')
R = cv2.Rodrigues(np.array([.08,-.04,.02]))[0] @ np.diag([1.,-1.,-1.])
r = cv2.Rodrigues(R)[0]
C = np.array([[.12],[-.1],[5.]])
t = -R @ C
for yaw in [0., .35, -.27]:
    obj = object_points(centers,.1,yaw)
    image = cv2.projectPoints(obj,r,t,K,distortion)[0].reshape(-1,2)
    estimated_yaw = estimate_marker_yaw(image,centers,K,distortion)
    assert abs(yaw-estimated_yaw) < 1e-6
    fitted_obj = object_points(centers,.1,estimated_yaw)
    result = solve(fitted_obj,image,K,distortion)
    np.testing.assert_allclose(result['t_camera_to_world'],C.ravel(),atol=1e-6)
    np.testing.assert_allclose(pixel_to_ground(image,K,distortion,result['H_undistorted_pixel_to_world_xy']),obj[:,:2],atol=1e-5)
    if yaw == 0:
        bad=image.copy()
        bad[:4] = bad[[1,2,3,0]]
        try:
            estimate_marker_yaw(bad,centers,K,distortion)
        except ValueError:
            pass
        else:
            raise AssertionError('Rotated marker accepted')
with tempfile.TemporaryDirectory(dir=root) as td:
    args=SimpleNamespace(output=Path(td),camera=0,intrinsics=root/'camera_calibration.npz',
        dictionary='DICT_6X6_250',ids=[0,1,2,3],marker_size=.1,
        field_width=float(np.ptp(centers[:,0])),field_length=float(np.ptp(centers[:,1])),
        max_rms=2.,max_corner=5.,layout_metadata=dict(measured_center_distances_m=SITE_DISTANCES_M,
        layout_distance_residuals_m=errors,distance_pairs_index=PAIRS))
    save_result(result,args,K,distortion,size,centers)
    saved=next(Path(td).glob('*.npz'))
    with np.load(saved,allow_pickle=False) as data:
        np.testing.assert_allclose(data['measured_center_distances_m'],SITE_DISTANCES_M)
    assert len(json.loads(saved.with_suffix('.json').read_text())['layout_distance_residuals_m'])==6
print('PASS: site distance fit, exact recovery, unit-error rejection, shared yaw, PnP, floor XY, NPZ/JSON')
