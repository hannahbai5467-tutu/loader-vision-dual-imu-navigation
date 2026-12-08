"""Calibrate a component gate from manual tape boxes, using original TRAIN only.

Native CVAT boxes preserve their rotation. Legacy YOLO boxes are retained as
coarse positive regions; missing labels are never converted into negatives.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from loader_pose_fusion import Dataset,write_json,save_image
from pose_features import FeatureConfig,extract_features,debug_overlay
from tape_shape_filter import FILTER_VERSION,component_geometry,filter_components

ROOT=Path(__file__).resolve().parent
BASE=Path('E:/rob/identify/胶带精修代表样本_四姿态_64张')
OUT=ROOT/'tape_shape_narrow_calibration'
FONT='C:/Windows/Fonts/msyh.ttc'


def box_corners(x1,y1,x2,y2,angle):
    center=np.array([(x1+x2)/2,(y1+y2)/2])
    corners=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],float)-center
    a=np.radians(angle);rotation=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return corners@rotation.T+center


def load_annotations(mapping):
    annotations=[];audit=[]
    for name in ['白条低位卸载.zip','高位装载new.zip','高位卸载new.zip']:
        path=BASE/name
        with zipfile.ZipFile(path) as z:
            names=z.namelist();image_index={PurePosixPath(n).name:n for n in names if n.lower().endswith(('.jpg','.png','.jpeg'))}
            exported=[]
            if 'annotations.xml' in names:
                xml=ET.fromstring(z.read('annotations.xml'))
                for element in xml.findall('image'):
                    filename=PurePosixPath(element.attrib['name']).name
                    for box in element.findall('box'):
                        a=box.attrib
                        x1,y1,x2,y2=[float(a[k]) for k in ['xtl','ytl','xbr','ybr']]
                        angle=float(a.get('rotation',0))
                        exported.append({'filename':filename,'corners':box_corners(x1,y1,x2,y2,angle).tolist(),
                                         'width_px':x2-x1,'height_px':y2-y1,'rotation_deg':angle,
                                         'annotation_format':'cvat_rotated_box' if angle else 'cvat_box'})
            else:
                for n in names:
                    if not n.startswith('labels/') or not n.endswith('.txt'):continue
                    stem=PurePosixPath(n).stem
                    filename=next(k for k in image_index if PurePosixPath(k).stem==stem)
                    reference=mapping[filename];w,h=reference['image_size']
                    for line in z.read(n).decode('utf-8-sig').splitlines():
                        if not line.strip():continue
                        values=list(map(float,line.split()))
                        if len(values)!=5:raise ValueError(n)
                        _,cx,cy,bw,bh=values
                        x1,y1,x2,y2=cx*w-bw*w/2,cy*h-bh*h/2,cx*w+bw*w/2,cy*h+bh*h/2
                        exported.append({'filename':filename,'corners':box_corners(x1,y1,x2,y2,0).tolist(),
                                         'width_px':bw*w,'height_px':bh*h,'rotation_deg':0,
                                         'annotation_format':'legacy_yolo_axis_box'})
            for item in exported:
                reference=mapping[item['filename']]
                data=z.read(image_index[item['filename']])
                if hashlib.sha256(data).hexdigest()!=reference['sha256']:raise ValueError('Image mismatch: '+item['filename'])
                annotations.append({**item,'archive':str(path),'member':reference['source_member'],
                                    'pose_class':reference['class_name'],'original_split':reference['original_split']})
            audit.append({'archive':str(path),'images':len(image_index),'annotated_images':len(set(r['filename'] for r in exported)),
                          'boxes':len(exported),'rotated_boxes':sum(r['rotation_deg']!=0 for r in exported),
                          'missing_label_images':sorted(set(image_index)-set(r['filename'] for r in exported)),
                          'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    return annotations,audit


def full_white_mask(debug,image_shape):
    d=debug['arm'];mask=np.zeros(image_shape[:2],np.uint8)
    if d:
        x1,y1,x2,y2=d['bounds'];mask[y1:y2,x1:x2]=d['white_mask']
    return mask>0


def candidate_matches(mask,gt,scale):
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    candidates=[]
    for i in range(1,count):
        if stats[i,cv2.CC_STAT_AREA]<2:continue
        yy,xx=np.nonzero(labels==i)
        overlap=int(gt[yy,xx].sum())
        if overlap<2:continue
        geometry=component_geometry(np.column_stack([xx,yy]),scale)
        center=np.round(geometry['center_xy']).astype(int)
        if not gt[np.clip(center[1],0,gt.shape[0]-1),np.clip(center[0],0,gt.shape[1]-1)]:continue
        candidates.append({**geometry,'overlap_pixels':overlap})
    return sorted(candidates,key=lambda x:x['overlap_pixels'],reverse=True)


def review_tile(image,annotation,unfiltered,filtered):
    corners=np.asarray(annotation['corners'])
    lo=np.maximum(np.floor(corners.min(axis=0)-45).astype(int),0)
    hi=np.minimum(np.ceil(corners.max(axis=0)+45).astype(int),[image.shape[1],image.shape[0]])
    crop=image[lo[1]:hi[1],lo[0]:hi[0]].copy()
    original=unfiltered[lo[1]:hi[1],lo[0]:hi[0]]
    kept=filtered[lo[1]:hi[1],lo[0]:hi[0]]
    rejected=original&~kept
    crop[kept]=(crop[kept]*.4+np.array([0,0,255])*.6).astype(np.uint8)
    crop[rejected]=(crop[rejected]*.4+np.array([255,0,255])*.6).astype(np.uint8)
    cv2.polylines(crop,[np.round(corners-lo).astype(np.int32)],True,(0,230,0),1)
    tile=Image.new('RGB',(390,330),'#f5f6f8');draw=ImageDraw.Draw(tile)
    small=ImageFont.truetype(FONT,14);font=ImageFont.truetype(FONT,16)
    draw.text((7,4),annotation['filename'][:46],font=small,fill='#172232')
    draw.text((7,25),f"人工框旋转 {annotation['rotation_deg']:.1f}°  长宽比 {annotation['box_aspect']:.2f}",font=font,fill='#172232')
    draw.text((7,47),f"原{annotation['original_split']}  候选检出 {annotation['before_found']} → {annotation['after_found']}",font=font,fill='#172232')
    im=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));factor=min(370/im.width,250/im.height)
    im=im.resize((round(im.width*factor),round(im.height*factor)),Image.Resampling.NEAREST)
    tile.paste(im,((390-im.width)//2,75+(250-im.height)//2))
    return tile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--roi-envelope',action='store_true',help='Experimental wider TRAIN box-envelope ROI; not enabled by default')
    parser.add_argument('--out',default=str(OUT))
    args=parser.parse_args()
    global_out=Path(args.out).resolve()
    # Local alias lets experiments preserve earlier calibration artifacts.
    output=global_out
    output.mkdir(exist_ok=True)
    manifest=json.loads((BASE/'样本清单.json').read_text(encoding='utf-8'))
    mapping={r['cvat_filename']:r for r in manifest['records']}
    cache=json.loads((ROOT/'results/feature_cache.json').read_text(encoding='utf-8'))
    cached={r['member']:r for r in cache['records']}
    annotations,audit=load_annotations(mapping)
    dataset=Dataset(cache['metadata']['dataset']['path'])
    longitudinal=[];lateral=[]
    for a in annotations:
        if a['original_split']!='train':continue
        geometry=cached[a['member']]['geometry'];origin=np.array(geometry['origin_px'])
        forward=np.array(geometry['front_axis_xy']);side=np.array([-forward[1],forward[0]])
        delta=np.array(a['corners'])-origin;scale=geometry['reference_width_px']
        longitudinal.extend((delta@forward/scale).tolist());lateral.extend((delta@side/scale).tolist())
    learned_roi={'forward_min':round(float(min(longitudinal)-.04),6),
                 'forward_max':round(float(max(longitudinal)+.04),6),
                 'side_half_width':round(float(max(abs(np.array(lateral)))+.03),6)}
    pass_gate={'version':FILTER_VERSION,'min_pixels':1,'max_aspect':1e9,'min_minor_scale':0.,
               'max_major_scale':1e9}
    if args.roi_envelope:pass_gate['arm_roi']=learned_roi
    measured=[];runtime={}
    for annotation in annotations:
        row=cached[annotation['member']];image,_=dataset.read(annotation['member'])
        _,geometry,debug=extract_features(image,row['keypoints'],FeatureConfig())
        scale=geometry['reference_width_px'];original_white=full_white_mask(debug,image.shape)
        _,_,roi_debug=extract_features(image,row['keypoints'],FeatureConfig(shape_filter=pass_gate))
        white=full_white_mask(roi_debug,image.shape)
        gt=np.zeros(image.shape[:2],np.uint8)
        cv2.fillConvexPoly(gt,np.round(annotation['corners']).astype(np.int32),255)
        matches=candidate_matches(white,gt>0,scale)
        original_matches=candidate_matches(original_white,gt>0,scale)
        a,b=sorted([annotation['width_px'],annotation['height_px']],reverse=True)
        measurement={**annotation,'box_aspect':a/b,'box_minor_scale':b/scale,'box_major_scale':a/scale,
                     'reference_width_px':scale,'before_found':bool(matches),
                     'original_roi_found':bool(original_matches),
                     'before_candidate':matches[0] if matches else None}
        measured.append(measurement)
        runtime[annotation['member']]=(image,white,gt>0)
    training=[r for r in measured if r['original_split']=='train']
    positives=[r['before_candidate'] for r in training if r['before_candidate']]
    if len(positives)<5:raise ValueError('Insufficient TRAIN positive components')
    # Conservative TRAIN-only envelopes; no validation-based optimization.
    aspect=np.array([r['aspect'] for r in positives]);minor=np.array([r['minor_scale'] for r in positives]);major=np.array([r['major_scale'] for r in positives])
    box_aspect=np.array([r['box_aspect'] for r in training])
    config={'version':FILTER_VERSION,'min_pixels':2,
            'max_aspect':round(float(max(3.5,np.quantile(box_aspect,.95)*1.4,max(aspect)*1.2)),6),
            'min_minor_scale':round(float(min(minor)*.5),6),
            'max_major_scale':round(float(max(1.2,max(major)*1.2)),6)}
    if args.roi_envelope:config['arm_roi']=learned_roi
    write_json(output/'shape_filter.json',config)
    tiles=[]
    for r in measured:
        image,white,gt=runtime[r['member']]
        filtered,components=filter_components(white,r['reference_width_px'],config)
        matches=candidate_matches(filtered,gt,r['reference_width_px'])
        r['after_found']=bool(matches);r['after_candidate']=matches[0] if matches else None
        r['candidate_pixels_before']=int(white.sum());r['candidate_pixels_after']=int(filtered.sum())
        r['positive_region_white_before']=int((white&gt).sum());r['positive_region_white_after']=int((filtered&gt).sum())
        r['rejected_components']=sum(not c['accepted'] for c in components)
        tiles.append(review_tile(image,r,white,filtered))
    dataset.close()
    totals={}
    for split in ['train','val']:
        rr=[r for r in measured if r['original_split']==split]
        totals[split]={'annotated_boxes':len(rr),'before_found':sum(r['before_found'] for r in rr),
                       'original_roi_found':sum(r['original_roi_found'] for r in rr),
                       'after_found':sum(r['after_found'] for r in rr),
                       'lost_positive_regions':[r['filename'] for r in rr if r['before_found'] and not r['after_found']]}
    report={'archives':audit,'manual_boxes':len(measured),'calibration_train_boxes':len(training),
            'calibration_train_matched_candidates':len(positives),'validation_used_for_calibration':False,
            'configuration':config,'annotated_region_detection':totals,
            'calibration_rule':'max_aspect=max(3.5,1.4*TRAIN-box-aspect-q95,1.2*TRAIN-component-aspect-max); min_minor_scale=0.5*TRAIN-component-min; no validation tuning',
            'roi_strategy':'experimental_train_box_envelope' if args.roi_envelope else 'original_narrow_pose_guided_region',
            'manual_box_aspect_range':[min(r['box_aspect'] for r in measured),max(r['box_aspect'] for r in measured)],
            'manual_box_aspect_by_pose':{},
            'limitations':['GT is bounding boxes, not pixel-accurate tape masks.',
                          'Missing low_unload labels are unknown, not negatives.',
                          'Arm only: bucket tape has no corresponding manual shape examples.',
                          'Rejecting geometric outliers does not prove all retained candidates are tape.',
                          'Direction invariance is image-plane rotation only, not perspective invariance.']}
    for pose in sorted(set(r['pose_class'] for r in measured)):
        rr=[r for r in measured if r['pose_class']==pose]
        report['manual_box_aspect_by_pose'][pose]={'count':len(rr),'min':min(r['box_aspect'] for r in rr),
             'median':float(np.median([r['box_aspect'] for r in rr])),'max':max(r['box_aspect'] for r in rr)}
    write_json(output/'calibration_report.json',report);write_json(output/'manual_measurements.json',measured)
    fields=['filename','pose_class','original_split','annotation_format','rotation_deg','width_px','height_px',
            'box_aspect','box_minor_scale','original_roi_found','before_found','after_found','candidate_pixels_before','candidate_pixels_after',
            'positive_region_white_before','positive_region_white_after','rejected_components']
    with (output/'人工白条与候选测量.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in measured:writer.writerow({k:r.get(k) for k in fields})
    for pose in sorted(set(r['pose_class'] for r in measured)):
        chosen=[tiles[i] for i,r in enumerate(measured) if r['pose_class']==pose]
        sheet=Image.new('RGB',(390*4,330*((len(chosen)+3)//4)),'white')
        for i,t in enumerate(chosen):sheet.paste(t,((i%4)*390,(i//4)*330))
        sheet.save(output/(pose+'_人工框与过滤对照.jpg'),quality=94)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
