"""Create viewpoint-diverse ROI review, disagreement gallery and static plot."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from loader_pose_fusion import Dataset, make_review_tile, save_image
from pose_features import CLASS_NAMES, FeatureConfig, extract_features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default=str(Path(__file__).resolve().parent/'results'))
    args=parser.parse_args();out=Path(args.out)
    cache=json.loads((out/'feature_cache.json').read_text(encoding='utf-8'))
    report=json.loads((out/'evaluation.json').read_text(encoding='utf-8'))
    dataset=Dataset(cache['metadata']['dataset']['path'])
    rows=cache['records'];by_member={r['member']:r for r in rows}
    config=FeatureConfig(**cache['metadata']['feature_config'])
    # Farthest-point sampling of location and unit heading, separately per class.
    tiles=[]
    for cls in [0,1,2,3]:
        pool=[r for r in rows if r['label']==cls and r['feature_ok']]
        coords=np.array([[r['features'][n] for n in ['view_x','view_y','view_front_cos','view_front_sin']] for r in pool])
        chosen=[0]
        for _ in range(min(4,len(pool))-1):
            distances=np.min(((coords[:,None,:]-coords[chosen][None,:,:])**2).sum(axis=2),axis=1)
            distances[chosen]=-1
            chosen.append(int(np.argmax(distances)))
        for j,i in enumerate(chosen):
            row=pool[i];image,_=dataset.read(row['member'])
            _,_,debug=extract_features(image,row['keypoints'],config)
            tile=make_review_tile(image,row,debug)
            tiles.append(tile)
            save_image(out/'roi_examples'/f"{CLASS_NAMES[cls]}_diverse_{j+1}.jpg",tile)
    save_image(out/'roi_review_diverse.jpg',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    with (out/'validation_predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        predictions=list(csv.DictReader(f))
    variant=report['selected_variant'];tiles=[];details=[]
    for prediction in predictions:
        if prediction['truth']==prediction['yolo'] and prediction['truth']==prediction[variant]:continue
        row=by_member[prediction['member']];image,_=dataset.read(row['member'])
        _,_,debug=extract_features(image,row['keypoints'],config)
        tile=make_review_tile(image,row,debug)
        tile=cv2.copyMakeBorder(tile,0,52,0,0,cv2.BORDER_CONSTANT,value=(245,245,245))
        status=('CORRECTED' if prediction[variant]==prediction['truth'] else
                'NEW ERROR' if prediction['yolo']==prediction['truth'] else 'BOTH WRONG')
        color=(30,140,0) if status=='CORRECTED' else (0,0,200)
        cv2.putText(tile,f"POST={prediction[variant]} [{status}]",(8,409),cv2.FONT_HERSHEY_SIMPLEX,.44,color,1,cv2.LINE_AA)
        heading=np.degrees(np.arctan2(row['features']['view_front_sin'],row['features']['view_front_cos']))
        fraction=row['features']['tape_arm_white_fraction']
        cv2.putText(tile,f"Arm white={fraction:.3f}; heading={heading:.1f} deg",(8,432),cv2.FONT_HERSHEY_SIMPLEX,.43,(20,20,20),1,cv2.LINE_AA)
        tiles.append(tile)
        details.append({**prediction,'comparison':status,'arm_white_fraction':fraction,'heading_degrees':float(heading)})
    if tiles:
        while len(tiles)%3:tiles.append(np.full_like(tiles[0],255))
        save_image(out/'disagreements.jpg',np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]))
    (out/'disagreements.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf-8')
    dataset.close()
    # Scientific/static diagnostic figure; no interactive renderer required.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),constrained_layout=True)
    for cls,color in [(1,'#1675bc'),(3,'#e67820')]:
        pool=[r for r in rows if r['label']==cls and r['feature_ok']]
        headings=[np.degrees(np.arctan2(r['features']['view_front_sin'],r['features']['view_front_cos'])) for r in pool]
        fraction=[r['features']['tape_arm_white_fraction'] for r in pool]
        x=[r['features']['view_x'] for r in pool]
        axes[0].scatter(headings,fraction,s=17,alpha=.6,label=CLASS_NAMES[cls],color=color)
        axes[1].scatter(x,fraction,s=17,alpha=.6,label=CLASS_NAMES[cls],color=color)
    for ax in axes:
        ax.set_ylabel('Arm ROI white-candidate fraction')
        ax.grid(alpha=.2);ax.legend()
    axes[0].set_xlabel('Front reference image heading (degrees)')
    axes[1].set_xlabel('Front reference x / image width')
    fig.suptitle('Unloading states: white fractions overlap across viewpoints (all 718-image dataset)')
    fig.savefig(out/'white_fraction_viewpoints.png',dpi=160)
    plt.close(fig)
    print('Saved diverse ROI review, disagreement gallery, viewpoint plot.')


if __name__=='__main__':main()
