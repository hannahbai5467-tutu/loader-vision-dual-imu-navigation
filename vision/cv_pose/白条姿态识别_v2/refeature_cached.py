"""Recompute image features with frozen cached YOLO outputs; never alter baseline."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path

from loader_pose_fusion import Dataset,write_json,sha_file,save_image,make_review_tile
from pose_features import FeatureConfig,extract_features,FeatureError

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-results',default=str(ROOT/'results'))
    parser.add_argument('--out',default=str(ROOT/'results_shape_narrow'))
    parser.add_argument('--shape-filter',default=str(ROOT/'tape_shape_narrow_calibration/shape_filter.json'))
    args=parser.parse_args()
    old=Path(args.source_results).resolve();out=Path(args.out).resolve()
    if old==out:raise ValueError('Use a new output directory; preserve baseline')
    if (out/'feature_cache.json').exists():raise FileExistsError('Output cache exists; choose a new directory')
    cache=json.loads((old/'feature_cache.json').read_text(encoding='utf-8'))
    if sha_file(cache['metadata']['weights'])!=cache['metadata']['weights_sha256']:raise ValueError('Cached YOLO weights changed')
    shape=json.loads(Path(args.shape_filter).read_text(encoding='utf-8'))
    config=FeatureConfig(**{**cache['metadata']['feature_config'],'shape_filter':shape})
    source=Dataset(cache['metadata']['dataset']['path']);out.mkdir(parents=True,exist_ok=True)
    if {r['member'] for r in source.records}!={r['member'] for r in cache['records']}:raise ValueError('Incomplete cached pose dataset')
    rows=[];names=cache['feature_names'];review_counts={}
    for i,row in enumerate(cache['records']):
        row=dict(row);image,data=source.read(row['member'])
        if hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError('Image changed: '+row['member'])
        if row.get('keypoints'):
            try:
                f,g,debug=extract_features(image,row['keypoints'],config)
                if list(f)!=names:raise ValueError('Feature order changed')
                row.update(features=f,geometry=g,feature_ok=True,feature_error=None)
                count=review_counts.get(row['class_name'],0)
                if count<4:
                    save_image(out/'roi_examples'/(row['class_name']+f'_{count+1}.jpg'),make_review_tile(image,row,debug))
                    review_counts[row['class_name']]=count+1
            except FeatureError as exc:
                row.pop('features',None);row.update(feature_ok=False,feature_error=str(exc))
        rows.append(row)
        if (i+1)%120==0:print(f'Recomputed features {i+1}/{len(cache["records"])}',flush=True)
    source.close()
    metadata={**cache['metadata'],'feature_config':config.to_dict()}
    write_json(out/'feature_cache.json',{'metadata':metadata,'feature_names':names,'records':rows})
    with (out/'features.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cols=['member','split','class_name','yolo_class','feature_ok']+names
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        for r in rows:writer.writerow({**{k:r.get(k) for k in cols[:5]},**r.get('features',{})})
    if (old/'dataset_audit.json').exists():
        audit=json.loads((old/'dataset_audit.json').read_text(encoding='utf-8'))
        audit.update(metadata=metadata,reused_frozen_yolo_predictions=True)
        write_json(out/'dataset_audit.json',audit)
    write_json(out/'refeature_provenance.json',{'source_cache':str(old/'feature_cache.json'),
               'source_cache_sha256':sha_file(old/'feature_cache.json'),'shape_filter':shape,
               'all_image_hashes_verified':True,'yolo_rerun':False,'baseline_unchanged':True,
               'calibration_fit_partition':'original_train_only',
               'group_cv_scope':'Grouped CV fits only post-classifier; filter calibration used the original full train partition, not each CV fold.'})
    print('Saved',len(rows),'records to',out,flush=True)


if __name__=='__main__':main()
