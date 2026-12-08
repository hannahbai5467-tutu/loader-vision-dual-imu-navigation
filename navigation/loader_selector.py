"""Select current observations by continuity, never invent a pose or track ID."""
import math
import threading
from collections import OrderedDict
import numpy as np

class LoaderSelector:
    def __init__(self):
        self.lock=threading.RLock();self.position=None;self.stamp=None;self.cache=OrderedDict();self.detail={}
    def select(self,candidates,stamp,polygon=None):
        with self.lock:
            if stamp in self.cache:return self.cache[stamp]
            rows=[]
            for index,loader in enumerate(candidates):
                xy=np.asarray(loader.get('position',{}).get('ground_xy_m'),float)
                if xy.shape!=(2,) or not np.isfinite(xy).all():continue
                if len(candidates)>1 and polygon is not None:
                    poly=np.asarray(polygon,float);edges=np.roll(poly,-1,axis=0)-poly;d=xy-poly
                    cross=edges[:,0]*d[:,1]-edges[:,1]*d[:,0]
                    if not (np.all(cross>=-1e-10) or np.all(cross<=1e-10)):continue
                confidence=loader.get('detection_confidence',0.)
                if not isinstance(confidence,(int,float)) or not math.isfinite(confidence):confidence=0.
                distance=0. if self.position is None else float(np.linalg.norm(xy-self.position))
                rows.append(((distance,-confidence,index),loader,xy))
            if not rows:raise ValueError('No valid current loader position')
            _,chosen,xy=min(rows,key=lambda r:r[0])
            strategy='highest_confidence' if self.position is None else 'nearest_previous_position'
            if self.stamp is None or stamp>self.stamp:
                self.position=xy.copy();self.stamp=stamp
                self.detail=dict(candidate_count=len(rows),strategy=strategy,selected_index=chosen.get('index'),
                    selected_position_m=xy.tolist(),capture_epoch=stamp)
            self.cache[stamp]=chosen
            while len(self.cache)>16:self.cache.popitem(last=False)
            return chosen
    def status(self):
        with self.lock:return dict(self.detail)
