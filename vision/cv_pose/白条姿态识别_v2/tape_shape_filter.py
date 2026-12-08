"""Rotation-aware white-component gate. No class decision is made here."""
from __future__ import annotations
import cv2
import numpy as np

FILTER_VERSION = "rotated-component-shape-v1"


def component_geometry(points, reference_width):
    points=np.asarray(points,dtype=np.float32).reshape(-1,2)
    if len(points)==0:raise ValueError("Empty component")
    rect=cv2.minAreaRect(points)
    major,minor=sorted(rect[1],reverse=True)
    # Include pixel support so a one-pixel line has thickness one, not zero.
    major,minor=float(major+1),float(minor+1)
    return {"major_px":major,"minor_px":minor,"aspect":major/minor,
            "minor_scale":minor/reference_width,"major_scale":major/reference_width,
            "area_scale2":len(points)/reference_width**2,"pixel_count":int(len(points)),
            "center_xy":points.mean(axis=0).tolist(),"corners":cv2.boxPoints(rect).tolist()}


def filter_components(mask, reference_width, configuration):
    if configuration.get("version")!=FILTER_VERSION:raise ValueError("Unknown tape shape filter version")
    if not np.isfinite(reference_width) or reference_width<=0:raise ValueError("Invalid reference width")
    binary=np.asarray(mask,dtype=np.uint8)
    if binary.ndim!=2:raise ValueError("Expected a 2D candidate mask")
    count,labels,stats,_=cv2.connectedComponentsWithStats((binary>0).astype(np.uint8),8)
    accepted=np.zeros(binary.shape,dtype=bool);records=[]
    for i in range(1,count):
        yy,xx=np.nonzero(labels==i)
        geometry=component_geometry(np.column_stack([xx,yy]),reference_width)
        reasons=[]
        if geometry['pixel_count']<configuration['min_pixels']:reasons.append('too_few_pixels')
        if geometry['aspect']>configuration['max_aspect']:reasons.append('too_elongated')
        if geometry['minor_scale']<configuration['min_minor_scale']:reasons.append('too_thin_for_vehicle_scale')
        if geometry['major_scale']>configuration['max_major_scale']:reasons.append('too_long_for_vehicle_scale')
        if not reasons:accepted[yy,xx]=True
        records.append({**geometry,'accepted':not reasons,'rejection_reasons':reasons})
    return accepted,records
