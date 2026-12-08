"""Stationary manual WORLD anchoring; no vision, sensor writes or inferred mounting."""
from __future__ import annotations
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean,pstdev,median
from .imu_geometry import (wrap,norm,validate_rotation,orientation,mean_rotation,
                           angle_between_rotations,matmul,transpose,euler_matrix,mounting_from_vector_pairs)

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def _mean3(rows,key):return [mean(r[key][i] for r in rows) for i in range(3)]
def _std3(rows,key):return [pstdev(r[key][i] for r in rows) for i in range(3)]

def _elapsed(rows):
    if all(r['mcu_uart_rx_time_us'] is not None for r in rows):
        values=[r['mcu_uart_rx_time_us'] for r in rows]
        deltas=[((b-a)&0xffffffff)/1e6 for a,b in zip(values,values[1:])]
        basis='mcu_uart_frame_end_not_internal_sample_time'
    else:
        deltas=[b['record_time_s']-a['record_time_s'] for a,b in zip(rows,rows[1:])]
        basis=rows[0]['record_time_basis']
    if any(d<=0 or d>3600 for d in deltas):raise ValueError('Duplicate, backwards or implausibly separated reference timestamps')
    return sum(deltas),basis

def build_calibration(samples,config,manual,*,input_path=None,parse_quality=None):
    errors=[];warnings=[]
    result={'schema_version':1,'calibration_status':'invalid','created_utc':datetime.now(timezone.utc).isoformat(),
            'data_origin':'synthetic' if any(s.get('simulated') for s in samples) else 'provided_reference_not_independently_measured_by_software',
            'world_frame':config['world_frame'],'vehicle_reference':{'Lf_cm':config['vehicle_geometry']['Lf_m']*100,
            'Lr_cm':config['vehicle_geometry']['Lr_m']*100,'front_world_heading_deg':None,'rear_world_heading_deg':None,
            'articulation_reference_deg':None,'articulation_zero_deg':None},
            'calibration_quality':{'sample_count':{},'sample_frequency_hz':{},'gyro_noise':{},'time_sync_error_ms':None},
            'long_term_absolute_heading_valid':False,'heading_drift_bound_deg':None,
            'manual_reference':dict(manual),'orientation_convention':dict(config['orientation']),
            'missing_requirements':errors,'warnings':warnings}
    if input_path:
        result['input_file']=str(Path(input_path).resolve())
        result['input_sha256']=hashlib.sha256(Path(input_path).read_bytes()).hexdigest()
    if parse_quality:
        result['input_quality']=parse_quality
        if parse_quality['parse_errors']:errors.append('Input records contain unresolved parse errors')
    if manual.get('operator_confirmed') is not True:errors.append('Manual WORLD physical placement is not confirmed')
    if manual.get('stationary_confirmed') is not True:errors.append('Operator has not confirmed a stationary reference')
    front=manual.get('front_world_heading_deg');alpha=manual.get('articulation_reference_deg')
    rear=manual.get('rear_world_heading_deg')
    if front is not None and rear is not None and alpha is None:
        alpha=math.degrees(wrap(math.radians(front-rear)))
    if front is not None and rear is not None and alpha is not None:
        if abs(wrap(math.radians(front-rear-alpha)))>1e-7:
            errors.append('Manual front/rear headings conflict with physical articulation reference')
    if manual.get('mechanically_straight') is True:
        if alpha is None:alpha=0.
        elif abs(alpha)>1e-8:errors.append('Mechanically straight conflicts with nonzero physical articulation reference')
    if front is None or alpha is None:errors.append('Manual front WORLD heading and physical articulation reference are required')
    else:
        if not all(math.isfinite(float(v)) for v in [front,alpha]):errors.append('Nonfinite manual heading')
        else:result['vehicle_reference'].update(front_world_heading_deg=math.degrees(wrap(math.radians(front))),
                  rear_world_heading_deg=math.degrees(wrap(math.radians(front-alpha))),articulation_reference_deg=math.degrees(wrap(math.radians(alpha))),
                  articulation_zero_deg=0.,zero_definition='mechanical_straight_body_axes_reference_not_raw_sensor_yaw_zero')
    convention=config['orientation']
    if convention.get('gyro_right_hand_axes_confirmed') is not True:errors.append('Gyroscope axis sign convention is unconfirmed')
    threshold=config['quality_thresholds'];all_boots=set()
    for name in ('front','rear'):
        rows=[s for s in samples if s['sensor']==name]
        spec=config['sensors'][name]
        item={'sensor_id':spec['sensor_id'],'mounting_description':spec['mounting_description'],
              'mounting_transform':None,'reference_orientation':None,'world_from_internal_reference':None,
              'reference_body_to_world':None,'gyro_bias':None,'accel_reference':None,'accelerometer_bias':None,
              'gravity_direction_sensor':None,'raw_reference_euler_deg':None,'boot_id':None}
        result[name+'_imu']=item
        result['calibration_quality']['sample_count'][name]=len(rows)
        if len(rows)<threshold['minimum_samples_per_sensor']:
            errors.append(name+': insufficient reference samples');continue
        boots={s['boot_id'] for s in rows};all_boots.update(boots)
        if len(boots)!=1:errors.append(name+': mixed boot sessions')
        item['boot_id']=next(iter(boots)) if len(boots)==1 else None
        if config['runtime']['bind_calibration_to_boot'] and item['boot_id'] is None:errors.append(name+': missing boot/session identity')
        try:
            duration,basis=_elapsed(rows)
            result['calibration_quality']['sample_frequency_hz'][name]={'value':(len(rows)-1)/duration,'time_basis':basis,'duration_s':duration}
            if duration<threshold['minimum_duration_s']:errors.append(name+': reference duration too short')
        except ValueError as e:errors.append(name+': '+str(e))
        bias=_mean3(rows,'gyro_rad_s');accel=_mean3(rows,'accel_m_s2')
        gyro_std=_std3(rows,'gyro_rad_s');accel_std=_std3(rows,'accel_m_s2')
        item.update(gyro_bias=bias,accel_reference=accel,
                    normalized_static_accel_direction=[v/norm(accel) for v in accel] if norm(accel)>1e-8 else None)
        result['calibration_quality']['gyro_noise'][name]=gyro_std
        item['accel_std_m_s2']=accel_std
        if max(gyro_std)>threshold['maximum_gyro_std_rad_s'] or norm(bias)>threshold['maximum_mean_gyro_rad_s']:
            errors.append(name+': gyroscope stationary check failed')
        if max(accel_std)>threshold['maximum_accel_std_m_s2'] or not .75*9.80665<norm(accel)<1.25*9.80665:
            errors.append(name+': acceleration stationary/gravity magnitude check failed')
        sense=convention.get('accel_measurement_kind')
        if norm(accel)>1e-8 and sense in ('specific_force','gravity_vector'):
            sign=-1 if sense=='specific_force' else 1
            item['gravity_direction_sensor']=[sign*v/norm(accel) for v in accel]
        if all(s['euler_deg'] is not None for s in rows):
            item['raw_reference_euler_deg']=[math.degrees(math.atan2(mean(math.sin(math.radians(s['euler_deg'][i])) for s in rows),
                                  mean(math.cos(math.radians(s['euler_deg'][i])) for s in rows))) for i in range(3)]
        try:
            supplied=spec.get('sensor_to_body_rotation')
            mounting=validate_rotation(supplied) if supplied is not None else mounting_from_vector_pairs(spec.get('mounting_vector_pairs'))
            item['mounting_transform_source']='explicit_manual_matrix' if supplied is not None else 'manual_noncollinear_vector_pairs'
            item['mounting_transform']=mounting
            rotations=[orientation(s,convention) for s in rows]
            reference=mean_rotation(rotations)
            item['reference_orientation']=reference
            spread=max(angle_between_rotations(reference,r) for r in rotations)
            item['orientation_spread_rad']=spread
            if spread>threshold['maximum_orientation_spread_rad']:errors.append(name+': orientation moved during reference')
            roll,pitch=manual.get(name+'_roll_deg'),manual.get(name+'_pitch_deg')
            heading=result['vehicle_reference'][name+'_world_heading_deg']
            if roll is None or pitch is None or heading is None:
                raise ValueError('Manual reference body roll/pitch or explicitly confirmed level placement is missing')
            body_world=euler_matrix([math.radians(v) for v in [roll,pitch,heading]],'ZYX')
            item['reference_body_to_world']=body_world
            item['world_from_internal_reference']=matmul(matmul(body_world,mounting),transpose(reference))
        except (ValueError,TypeError) as e:errors.append(name+': '+str(e))
        if any(s.get('crc_valid') is None for s in rows):warnings.append(name+': file has no per-record CRC evidence; not fabricated')
    if len(all_boots)>1:errors.append('Front/rear reference records span different MCU boots')
    front_rows=[s for s in samples if s['sensor']=='front' and s['mcu_uart_rx_time_us'] is not None]
    rear_rows=[s for s in samples if s['sensor']=='rear' and s['mcu_uart_rx_time_us'] is not None]
    if front_rows and rear_rows:
        differences=[min(abs(((a['mcu_uart_rx_time_us']-b['mcu_uart_rx_time_us']+2**31) % 2**32)-2**31) for b in rear_rows)/1000 for a in front_rows]
        result['calibration_quality']['time_sync_error_ms']={'median_nearest_mcu_uart_end_ms':median(differences),
                                'maximum_nearest_ms':max(differences),'actual_internal_sampling_sync_error_ms':None}
        if median(differences)>config['runtime']['maximum_pair_delta_s']*1000:
            warnings.append('Current stream spacing exceeds live pair tolerance; stationary averages do not establish live synchronization')
    warnings.append('Single-pose acceleration reference is not a full three-axis accelerometer bias calibration')
    warnings.append('Manual heading anchor plus relative IMU attitude may drift; never long-term absolute heading')
    result['missing_requirements']=list(dict.fromkeys(errors))
    result['warnings']=list(dict.fromkeys(warnings))
    if not errors:result['calibration_status']='synthetic_test_calibration' if result['data_origin']=='synthetic' else 'calibrated_manual_reference'
    return result

def write_report(result,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    (directory/'imu_calibration.json').write_text(text+'\n',encoding='utf-8')
    lines=['IMU phase-1 manual reference report','status: '+result['calibration_status'],
           'WORLD reference comes only from operator physical placement.',text]
    (directory/'calibration_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return directory/'imu_calibration.json'
