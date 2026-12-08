"""World-plane frame headings from the user's transverse keypoint pairs.

Front: 1-2, 3-4, 5-6, 7-8, 9-10. Rear: 11-12, 13-14, 15-16.
The rear-to-front group-centroid vector resolves the perpendicular's 180-degree
ambiguity. These are ground-projected estimates, not recovered 3D frame poses.
"""
import math

FRONT = ((1,2),(3,4),(5,6),(7,8),(9,10))
REAR = ((11,12),(13,14),(15,16))

def wrap(angle):
    return math.atan2(math.sin(angle),math.cos(angle))

def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)

def estimate_frame_heading(records):
    result={'valid':False,'method':'world_pair_perpendicular_circular_mean',
            'front_pairs':FRONT,'rear_pairs':REAR,'coordinate_frame':'WORLD',
            'angle_convention':'+X=0,+Y=pi/2,CCW positive',
            'projection':'calibrated_ground_plane','reason':None}
    try:
        points={}
        for record in records:
            key=record.get('id')
            if key in points:raise ValueError('duplicate_keypoint')
            if record.get('valid'):
                xy=record.get('ground_xy_m')
                if isinstance(xy,(list,tuple)) and len(xy)==2 and all(finite(v) for v in xy):points[key]=xy
        if any(i not in points for i in range(1,17)):raise ValueError('all_16_world_keypoints_required')
        def center(ids):return [sum(points[i][j] for i in ids)/len(ids) for j in (0,1)]
        front_center=center(tuple(range(1,11)));rear_center=center(tuple(range(11,17)))
        axis=[front_center[j]-rear_center[j] for j in (0,1)]
        length=math.hypot(*axis)
        if length<1e-6:raise ValueError('front_rear_direction_ambiguous')
        axis=[v/length for v in axis]
        def average(pairs):
            normals=[]
            for a,b in pairs:
                dx,dy=(points[b][j]-points[a][j] for j in (0,1))
                width=math.hypot(dx,dy)
                if width<1e-6:raise ValueError('degenerate_pair')
                normal=[-dy/width,dx/width]
                dot=sum(normal[j]*axis[j] for j in (0,1))
                if abs(dot)<1e-6:raise ValueError('perpendicular_forward_ambiguous')
                normals.append([v if dot>0 else -v for v in normal])
            vector=[sum(v[j] for v in normals)/len(normals) for j in (0,1)]
            concentration=math.hypot(*vector)
            if concentration<1e-6:raise ValueError('inconsistent_pair_directions')
            angle=math.atan2(vector[1],vector[0])
            spread=max(abs(wrap(math.atan2(v[1],v[0])-angle)) for v in normals)
            return angle,concentration,spread
        front,fc,fs=average(FRONT);rear,rc,rs=average(REAR)
        result.update(valid=True,front_heading_rad=front,rear_heading_rad=rear,
                      front_concentration=fc,rear_concentration=rc,
                      front_max_deviation_rad=fs,rear_max_deviation_rad=rs,
                      front_center_m=front_center,rear_center_m=rear_center)
    except (ValueError,TypeError,KeyError) as error:result['reason']=str(error)
    return result
