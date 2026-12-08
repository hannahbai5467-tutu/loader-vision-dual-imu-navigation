"""Audit, extract, train and run a four-state post-classifier for loader16.

Run `python loader_pose_fusion.py --help`. No original data or weights are edited.
Class labels come from the supplied archive's class folders, not YOLO predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from pose_features import (CLASS_NAMES, CLASS_NAMES_CN, FEATURE_VERSION, FeatureConfig,
                           FeatureError, debug_overlay, extract_features)

ROOT = Path(__file__).resolve().parent
DEFAULT_ZIP = Path("E:/rob/identify/四姿态16点_最终训练与验证照片_718张.zip")
DEFAULT_OVERLAY = Path("E:/rob/identify/四姿态16点_最终训练与验证照片_718张_带骨架.zip")
DEFAULT_WEIGHTS = ROOT.parent / "best(2)(1).pt"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    data.tofile(str(path))


class Dataset:
    """Read a ZIP in place or an extracted images/train|val/class directory."""
    def __init__(self, source):
        self.source = Path(source).resolve()
        self.zip = zipfile.ZipFile(self.source) if self.source.is_file() else None
        if self.zip:
            all_names = self.zip.namelist()
        elif self.source.is_dir():
            all_names = [p.relative_to(self.source).as_posix() for p in self.source.rglob("*") if p.is_file()]
        else:
            raise FileNotFoundError(self.source)
        if len(all_names) != len(set(all_names)):
            raise ValueError("Dataset contains duplicate archive member paths")
        self.records = []
        for name in sorted(all_names):
            p = PurePosixPath(name.replace("\\", "/"))
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parts = p.parts
            classes = [c for c in CLASS_NAMES if c in parts[:-1]]
            splits = [s for s in ("train", "val", "test") if s in parts[:-1]]
            if len(classes) != 1 or len(splits) != 1:
                raise ValueError(f"Expected images/train|val/<class>/name.jpg: {name}")
            self.records.append({"member": name, "split": splits[0], "label": CLASS_NAMES.index(classes[0]),
                                 "class_name": classes[0], "filename": p.name})
        if not self.records:
            raise ValueError("No labeled images found")

    def read_bytes(self, member):
        return self.zip.read(member) if self.zip else (self.source / member).read_bytes()

    def read(self, member):
        data = self.read_bytes(member)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image: {member}")
        return image, data

    def close(self):
        if self.zip:
            self.zip.close()


def load_pose(weights, threads=4):
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"Local weights required (no download): {weights}")
    import torch
    torch.set_num_threads(threads)
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != "pose" or tuple(model.model.kpt_shape) != (16, 3):
        raise ValueError("This program requires a 16-keypoint, 3-channel YOLO pose checkpoint")
    names = {int(k): str(v) for k,v in model.names.items()}
    unknown = set(names.values()) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"Model class names must map explicitly to {CLASS_NAMES}; found {names}")
    return model


def detections(result):
    if result.boxes is None or result.keypoints is None:
        return []
    boxes = result.boxes.data.detach().cpu().numpy()
    points = result.keypoints.data.detach().cpu().numpy()
    output = []
    for box, kpts in zip(boxes, points):
        name = result.names[int(box[5])]
        if name not in CLASS_NAMES or kpts.shape != (16, 3):
            continue
        output.append({"bbox": box[:4].tolist(), "confidence": float(box[4]),
                       "yolo_class": CLASS_NAMES.index(name), "keypoints": kpts.tolist()})
    return sorted(output, key=lambda d: d["confidence"], reverse=True)


def make_review_tile(image, row, debug):
    overlay = debug_overlay(image, row["keypoints"], debug)
    pts = np.array(row["keypoints"])
    usable = pts[:,2] >= .25
    if usable.any():
        minimum, maximum = pts[usable,:2].min(axis=0), pts[usable,:2].max(axis=0)
    else:
        minimum, maximum = np.array(row["bbox"][:2]), np.array(row["bbox"][2:])
    minimum = np.maximum(0, minimum-30).astype(int)
    maximum = np.minimum([image.shape[1], image.shape[0]], maximum+30).astype(int)
    crop = overlay[minimum[1]:maximum[1], minimum[0]:maximum[0]]
    tile = np.full((390, 460, 3), 245, np.uint8)
    if crop.size:
        factor = min(440/crop.shape[1], 310/crop.shape[0])
        crop = cv2.resize(crop, None, fx=factor, fy=factor)
        tile[65:65+crop.shape[0], 10:10+crop.shape[1]] = crop
    title = f"GT={row['class_name']} YOLO={CLASS_NAMES[row['yolo_class']]}"
    cv2.putText(tile, title, (8,22), cv2.FONT_HERSHEY_SIMPLEX, .46, (20,20,20), 1, cv2.LINE_AA)
    cv2.putText(tile, row["filename"], (8,45), cv2.FONT_HERSHEY_SIMPLEX, .40, (20,20,20), 1, cv2.LINE_AA)
    return tile


def command_extract(args):
    shape_filter=json.loads(Path(args.shape_filter).read_text(encoding="utf-8")) if args.shape_filter else None
    config = FeatureConfig(shape_filter=shape_filter)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = Dataset(args.dataset)
    overlays = Dataset(args.overlays) if args.overlays and Path(args.overlays).exists() else None
    paired = (set(r["member"] for r in dataset.records) == set(r["member"] for r in overlays.records)) if overlays else None
    if paired is False:
        raise ValueError("Raw and skeleton archives do not have exactly matching image paths")
    if overlays:
        overlays.close()
    source_stamp = {"path": str(dataset.source), "sha256": sha_file(dataset.source)} if dataset.zip else {"path":str(dataset.source)}
    stamp = {"feature_version": FEATURE_VERSION, "feature_config": config.to_dict(),
             "dataset": source_stamp, "weights": str(Path(args.weights).resolve()),
             "weights_sha256": sha_file(args.weights), "imgsz": args.imgsz,
             "det_conf": args.det_conf, "device": args.device, "overlays_exactly_paired": paired}
    cache_path = out / "feature_cache.json"
    previous = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else None
    previous_stamp = json.loads(json.dumps(previous["metadata"])) if previous else None
    if previous_stamp:
        previous_stamp["feature_config"] = FeatureConfig(**previous_stamp["feature_config"]).to_dict()
    if previous and previous_stamp != stamp:
        raise ValueError("Cache configuration or weight fingerprint changed. Use a new --out directory.")
    rows = previous["records"] if previous else []
    done = {r["member"] for r in rows}
    pending = [r for r in dataset.records if r["member"] not in done]
    model = load_pose(args.weights, args.threads)
    stamp["model_names"] = model.names
    # Do not add runtime fields to the fingerprint used for resume.
    stamp.pop("model_names")
    started = time.perf_counter()
    feature_names = previous.get("feature_names", []) if previous else []
    tile_counts = Counter()
    tiles = []
    for offset in range(0, len(pending), args.batch):
        batch = pending[offset:offset+args.batch]
        decoded = [dataset.read(r["member"]) for r in batch]
        images = [x[0] for x in decoded]
        results = model.predict(images, imgsz=args.imgsz, conf=args.det_conf, device=args.device,
                                agnostic_nms=True, verbose=False, max_det=10)
        for source, (image, data), result in zip(batch, decoded, results):
            row = dict(source, image_size=[image.shape[1],image.shape[0]],
                       sha256=hashlib.sha256(data).hexdigest(),
                       decoded_sha256=hashlib.sha256(image.tobytes()).hexdigest())
            found = detections(result)
            row["detection_count"] = len(found)
            row.update(yolo_class=-1, feature_ok=False, feature_error=None)
            if found:
                row.update(found[0])  # Dataset is one real loader per image; report any multiple detections.
                try:
                    features, geometry, debug = extract_features(image, row["keypoints"], config)
                    row.update(features=features, geometry=geometry, feature_ok=True)
                    if feature_names and list(features) != feature_names:
                        raise RuntimeError("Feature order changed during extraction")
                    feature_names = list(features)
                    if tile_counts[row["class_name"]] < 4:
                        tiles.append(make_review_tile(image,row,debug))
                        tile_counts[row["class_name"]] += 1
                        save_image(out/"roi_examples"/(row["class_name"]+f"_{tile_counts[row['class_name']]:02d}.jpg"),tiles[-1])
                    if row["yolo_class"] != row["label"]:
                        save_image(out/"yolo_errors"/(row["class_name"]+"_"+row["filename"]),make_review_tile(image,row,debug))
                except FeatureError as exc:
                    row["feature_error"] = str(exc)
            else:
                row["feature_error"] = "No loader detected"
            rows.append(json_safe(row))
        write_json(cache_path, {"metadata": stamp, "feature_names": feature_names, "records": rows})
        print(f"Extracted {len(rows)}/{len(dataset.records)}; {time.perf_counter()-started:.1f}s", flush=True)
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0],255))
        sheet = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)])
        save_image(out/"roi_review.jpg",sheet)
    dataset.close()
    counts = Counter((r["split"], r["class_name"]) for r in rows)
    by_hash = {}
    for r in rows:
        by_hash.setdefault(r["decoded_sha256"],[]).append(r)
    duplicate_groups = [[{k:r[k] for k in ["member","split","class_name"]} for r in group]
                        for group in by_hash.values() if len(group)>1]
    audit = {"total":len(rows),"counts":{f"{s}/{c}":v for (s,c),v in counts.items()},
             "feature_ok":sum(r["feature_ok"] for r in rows),
             "missed":sum(r["yolo_class"]<0 for r in rows),
             "multiple_detections":sum(r["detection_count"]>1 for r in rows),
             "duplicate_decoded_image_groups":duplicate_groups,
             "paired_overlay_archive":paired,"metadata":stamp,
             "point_layout":"1-8 bucket cross-lines; 9-10 front reference; 11-16 rear body; no measured boom pivot/3D geometry"}
    write_json(out/"dataset_audit.json",audit)
    with (out/"features.csv").open("w",newline="",encoding="utf-8-sig") as f:
        cols=["member","split","class_name","yolo_class","feature_ok"]+feature_names
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
        for r in rows:
            writer.writerow({**{k:r.get(k) for k in cols[:5]},**r.get("features",{})})
    print(json.dumps({k:v for k,v in audit.items() if k not in ["metadata","duplicate_decoded_image_groups"]},ensure_ascii=False),flush=True)


def timestamp(member):
    match=re.search(r"WIN_(\d{8})_(\d{2})_(\d{2})_(\d{2})",member)
    if not match:
        return None
    return datetime.strptime("".join(match.groups()),"%Y%m%d%H%M%S").timestamp()


def temporal_groups(rows):
    """Acquisition blocks: <=120s between frames, <=5 minutes per block."""
    times=[timestamp(r["member"]) for r in rows]
    order=sorted(range(len(rows)),key=lambda i:(times[i] is None,times[i] or i))
    groups=np.empty(len(rows),dtype=int)
    group=-1;last=None;start=None
    for i in order:
        t=times[i]
        if t is None or last is None or t-last>120 or t-start>=300:
            group+=1;start=t
        groups[i]=group;last=t
    return groups,times


def feature_matrix(rows,names):
    return np.array([[r.get("features",{}).get(n,np.nan) if r.get("features",{}).get(n) is not None else np.nan
                      for n in names] for r in rows],dtype=np.float64)


def make_classifier():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    return make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                         RandomForestClassifier(n_estimators=300,max_depth=10,min_samples_leaf=2,
                                                max_features=.65,class_weight="balanced_subsample",
                                                random_state=42,n_jobs=2))


def measure(y,pred):
    from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score
    y=np.asarray(y);pred=np.asarray(pred)
    high=lambda a: np.isin(a,[2,3])
    loaded=lambda a: np.isin(a,[0,2])
    correct_detected=pred>=0
    return {"n":len(y),"accuracy":float(accuracy_score(y,pred)),
            "macro_f1":float(f1_score(y,pred,labels=list(range(4)),average="macro",zero_division=0)),
            "missed":int((pred<0).sum()),
            "height_accuracy":float(np.mean((high(y)==high(pred)) & correct_detected)),
            "load_unload_accuracy":float(np.mean((loaded(y)==loaded(pred)) & correct_detected)),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1,2,3]).tolist(),
            "classification_report":classification_report(y,pred,labels=[0,1,2,3],target_names=CLASS_NAMES,
                                                         output_dict=True,zero_division=0)}


def predict_rows(estimator,names,rows):
    pred=np.array([r["yolo_class"] for r in rows])
    usable=np.array([bool(r["feature_ok"]) for r in rows])
    if usable.any():
        pred[usable]=estimator.predict(feature_matrix([r for r in rows if r["feature_ok"]],names))
    return pred


def command_train(args):
    import joblib
    from sklearn.model_selection import StratifiedGroupKFold
    import sklearn
    out=Path(args.out).resolve()
    cache=json.loads((out/"feature_cache.json").read_text(encoding="utf-8"))
    rows=cache["records"];names=cache["feature_names"]
    # Refuse to train silently on an interrupted feature-extraction cache.
    source_path=Path(cache["metadata"]["dataset"]["path"])
    if source_path.exists():
        source=Dataset(source_path)
        expected={r["member"] for r in source.records}
        source.close()
        if expected!={r["member"] for r in rows}:
            raise ValueError("Feature extraction is incomplete; resume extract before train")
    if len({r["member"] for r in rows})!=len(rows):
        raise ValueError("Duplicate feature-cache records")
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="val"]
    if not train or not val:
        raise ValueError("Both original train and val partitions are required")
    # Remove exact duplicates of validation images from the post-classifier training set.
    val_hashes={r["decoded_sha256"] for r in val}
    duplicates=[r["member"] for r in train if r["decoded_sha256"] in val_hashes]
    train=[r for r in train if r["decoded_sha256"] not in val_hashes]
    hash_labels={}
    for r in rows:
        hash_labels.setdefault(r["decoded_sha256"],set()).add(r["label"])
    if any(len(x)>1 for x in hash_labels.values()):
        raise ValueError("Identical image pixels have contradictory class labels")
    variants={"geometry":[n for n in names if n.startswith("geom_")],
              "geometry_view":[n for n in names if n.startswith(("geom_","view_"))],
              "geometry_view_tape":names,
              "view_only_diagnostic":[n for n in names if n.startswith("view_")]}
    groups,times=temporal_groups(train)
    y=np.array([r["label"] for r in train])
    splitter=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
    folds=[]
    for fold,(a,b) in enumerate(splitter.split(np.zeros(len(train)),y,groups)):
        held_times=np.array([times[i] for i in b if times[i] is not None])
        retained=[i for i in a if times[i] is None or not len(held_times)
                  or np.min(np.abs(held_times-times[i]))>args.purge_seconds]
        retained=np.array(retained,dtype=int)
        if set(y[retained])!=set(range(4)) or set(y[b])!=set(range(4)):
            folds.append({"fold":fold,"skipped":True,"reason":"training or heldout block lacks a class",
                          "train_counts":dict(Counter(y[retained].tolist())),"heldout_counts":dict(Counter(y[b].tolist()))})
        else:
            folds.append({"fold":fold,"skipped":False,"train_indices":retained.tolist(),
                          "heldout_indices":b.tolist(),"purged":len(a)-len(retained)})
    cv={}
    for variant,selected in variants.items():
        truths=[];preds=[];fold_metrics=[]
        for fold in folds:
            if fold["skipped"]:
                continue
            fitting=[train[i] for i in fold["train_indices"] if train[i]["feature_ok"]]
            held=[train[i] for i in fold["heldout_indices"]]
            if set(r["label"] for r in fitting)!=set(range(4)):
                continue
            estimator=make_classifier()
            estimator.fit(feature_matrix(fitting,selected),[r["label"] for r in fitting])
            predicted=predict_rows(estimator,selected,held)
            actual=[r["label"] for r in held]
            fold_metrics.append({"fold":fold["fold"],**measure(actual,predicted)})
            truths.extend(actual);preds.extend(predicted.tolist())
        cv[variant]={"pooled":measure(truths,preds) if truths else None,"folds":fold_metrics}
        print("Grouped CV",variant,cv[variant]["pooled"]["accuracy"] if truths else "unavailable",flush=True)
    candidates=[v for v in variants if v!="view_only_diagnostic" and cv[v]["pooled"]]
    if candidates:
        # Model choice uses TRAIN groups only. Ties prefer fewer features.
        best=max(candidates,key=lambda v:(round(cv[v]["pooled"]["macro_f1"],8),-len(variants[v])))
        selected_reason="Highest pooled macro F1 in purged, grouped CV within original training partition; ties prefer fewer features"
    else:
        best="geometry_view"
        selected_reason="Grouped CV unavailable; predefined geometry_view fallback, not selected using validation results"
    fitted={};validation={"yolo":measure([r["label"] for r in val],[r["yolo_class"] for r in val])}
    validation_preds={"yolo":[r["yolo_class"] for r in val]}
    fitting=[r for r in train if r["feature_ok"]]
    if set(r["label"] for r in fitting)!=set(range(4)):
        raise ValueError("Usable training features must contain all four classes")
    for variant,selected in variants.items():
        estimator=make_classifier()
        estimator.fit(feature_matrix(fitting,selected),[r["label"] for r in fitting])
        predicted=predict_rows(estimator,selected,val)
        validation[variant]=measure([r["label"] for r in val],predicted)
        validation_preds[variant]=predicted.tolist()
        if variant!="view_only_diagnostic":
            bundle={"estimator":estimator,"feature_names":selected,"feature_version":FEATURE_VERSION,
                    "feature_config":cache["metadata"]["feature_config"],"weights_sha256":cache["metadata"]["weights_sha256"],
                    "weights_path":cache["metadata"]["weights"],"imgsz":cache["metadata"]["imgsz"],
                    "det_conf":cache["metadata"]["det_conf"],"class_names":CLASS_NAMES,
                    "variant":variant,"training_count":len(fitting),"sklearn_version":sklearn.__version__,
                    "validation_not_used_for_fit":True}
            joblib.dump(bundle,out/(variant+".joblib"))
            fitted[variant]=bundle
        print("Original val",variant,validation[variant]["accuracy"],flush=True)
    joblib.dump(fitted[best],out/"selected_classifier.joblib")
    baseline_cv=measure(y,[r["yolo_class"] for r in train])
    actual=np.array([r["label"] for r in val])
    yp=np.array(validation_preds["yolo"])
    cp=np.array(validation_preds[best])
    changed={"corrected_yolo_errors":[r["member"] for i,r in enumerate(val) if yp[i]!=actual[i] and cp[i]==actual[i]],
             "introduced_errors":[r["member"] for i,r in enumerate(val) if yp[i]==actual[i] and cp[i]!=actual[i]],
             "both_wrong":[r["member"] for i,r in enumerate(val) if yp[i]!=actual[i] and cp[i]!=actual[i]]}
    report={"class_order":CLASS_NAMES,"original_train_count":sum(r["split"]=="train" for r in rows),
            "train_after_duplicate_removal":len(train),"validation_count":len(val),
            "removed_train_duplicates_of_val":duplicates,"feature_valid_train":len(fitting),
            "temporal_group_count":int(len(set(groups))),"purge_seconds":args.purge_seconds,
            "folds":folds,"grouped_train_cv":cv,"yolo_original_train":baseline_cv,
            "original_validation":validation,"selected_variant":best,"selection_reason":selected_reason,
            "selected_vs_yolo":changed,
            "metadata":cache["metadata"],"limitations":[
                "Original train/val may contain adjacent frames. Grouped CV tests the post-classifier, not an independently retrained YOLO pipeline.",
                "The supplied YOLO checkpoint may already have seen grouped-CV images during its own training.",
                "White candidates are not manually verified tape masks; no calibrated physical angle or height is claimed.",
                "Fixed-camera location/heading are conditioning features, not perspective correction; an independent moved-vehicle video is still required.",
                "No camera was opened and no vehicle-control commands were sent during offline verification."]}
    write_json(out/"evaluation.json",report)
    with (out/"validation_predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["member","truth","feature_ok"]+list(validation_preds))
        for i,r in enumerate(val):
            writer.writerow([r["member"],r["class_name"],r["feature_ok"]]+[
                CLASS_NAMES[p[i]] if p[i]>=0 else "missed" for p in validation_preds.values()])
    # Training importances for inspection only, not a claim of causal tape importance.
    importance=fitted[best]["estimator"].steps[-1][1].feature_importances_
    imputer=fitted[best]["estimator"].steps[0][1]
    transformed=list(imputer.get_feature_names_out(variants[best]))
    write_json(out/"selected_feature_importances.json",sorted(
        [{"feature":n,"importance":float(v)} for n,v in zip(transformed,importance)],key=lambda x:-x["importance"]))
    make_report(out,report,rows)
    print("Selected",best,"(chosen without validation labels); saved",out/"selected_classifier.joblib",flush=True)


def make_report(out,report,rows):
    counts=Counter((r["split"],r["class_name"]) for r in rows)
    shape_filter=report["metadata"]["feature_config"].get("shape_filter")
    roi_description=("铲臂ROI由原train中的人工白条框校准为前参考坐标系内的矩形区域；范围见metadata中的shape_filter.arm_roi。"
                     if shape_filter and "arm_roi" in shape_filter else
                     "铲臂ROI是9—10中点至7—8中点附近的窄区域，不宣称这两个中点是真实机械转轴。")
    text=["# 四姿态16点：离线验证报告","",f"原图 {len(rows)} 张；使用模型 `{report['metadata']['weights']}`。",
          "", "骨架图仅用于核对点位，全部颜色特征均来自无骨架原图。四类真实标签取自用户提供的目录；未用 YOLO 预测类别充当监督标签。", "",
          "|姿态|train|val|","|---|---:|---:|"]
    for c,cn in zip(CLASS_NAMES,CLASS_NAMES_CN):
        text.append(f"|{cn}|{counts['train',c]}|{counts['val',c]}|")
    text += ["", "## 原划分验证集（并非新的独立实车测试）", "", "|方法|正确数/总数|四类准确率|高低位准确率|装卸准确率|",
             "|---|---:|---:|---:|---:|"]
    for name,m in report["original_validation"].items():
        text.append(f"|{name}|{round(m['accuracy']*m['n'])}/{m['n']}|{m['accuracy']:.2%}|{m['height_accuracy']:.2%}|{m['load_unload_accuracy']:.2%}|")
    changed=report["selected_vs_yolo"]
    text += ["",f"所选后处理纠正原YOLO错误 {len(changed['corrected_yolo_errors'])} 张，同时引入错误 {len(changed['introduced_errors'])} 张，双方都错 {len(changed['both_wrong'])} 张。",
             "程序默认只并列展示原类别与候选类别，不自动覆盖原结果；结果不保证后处理一定更好。"]
    text += ["", "## 训练集内部按拍摄时间分组验证", "",
             f"同一采集段最多5分钟；相邻帧间隔超过120秒另分段；每折排除距验证帧 {report['purge_seconds']} 秒以内的训练帧。",
             "这只能检查后处理分类器的泛化倾向：固定的 YOLO 可能已见过这些图片，不能据此声称整个流水线通过独立测试。", "",
             "|方法|分组验证准确率|Macro F1|覆盖张数|", "|---|---:|---:|---:|"]
    for name,r in report["grouped_train_cv"].items():
        m=r["pooled"]
        text.append(f"|{name}|{m['accuracy']:.2%}|{m['macro_f1']:.4f}|{m['n']}|" if m else f"|{name}|不可用|不可用|0|")
    text += ["",f"预先按训练集分组验证选择的版本：**{report['selected_variant']}**。同分时选较少特征；未根据验证集结果挑选。",
             "", "## 点位与测量边界", "",
             "- 1—8：铲斗上的四组横线；9—10：车前部参考横线；11—16：后车身参考。",
             "- "+roi_description,
             "- 前向由9—10横线的垂向确定，以后车身相对位置选正负；归一化尺度为9—10图像长度。",
             "- 蓝色轮廓为铲臂ROI、绿色为铲斗ROI，红色为保留的白色候选；启用过滤时紫色为被几何规则排除的候选。保留候选仍可能包含反光。",
             "- 特征包含原图位置和朝向，未把地面单应性用于抬臂，也未把图像角度当真实机械角度。",
             "- 数据必须覆盖每种姿态的不同位置和朝向；缺失视角不能由软件自动补齐。",
             "- 关键点缺失或几何无效时保留YOLO原类别，附带回退原因；白条为零不直接判低位。",
             "- 实时程序默认compare模式：最终类别保留YOLO，另外输出后处理候选类别；显式--mode replace才替换。",
             "- 若启用人工标定过滤器，分组CV仍仅拟合后分类器；过滤参数在整个原train上校准，不能当作完整流水线的独立分组测试。",
             "", "## 当前结果的适用范围", ""]
    text += ["- "+x for x in ["原train/val可能含连续相邻帧，不能替代新拍摄的视频或独立批次。",
             "view_only_diagnostic若也能得到较高准确率，说明位置/朝向与类别有相关性，需要补充同视角四姿态配对数据。",
             "模型文件仅用train拟合，保留val；没有使用全部718张重拟合来抬高报告成绩。",
             "未启动摄像头、未连接车辆控制、未修改原数据和原权重。"]]
    (out/"验证报告.md").write_text("\n".join(text)+"\n",encoding="utf-8")


class PoseRefiner:
    """Can be called directly in an existing YOLO frame loop."""
    def __init__(self,classifier,weights=None,allow_weight_mismatch=False,mode="compare"):
        import joblib
        self.bundle=joblib.load(classifier)  # Load only your own/local trusted classifier files.
        if self.bundle["feature_version"]!=FEATURE_VERSION:
            raise ValueError("Classifier feature version mismatch")
        if weights and sha_file(weights)!=self.bundle["weights_sha256"] and not allow_weight_mismatch:
            raise ValueError("YOLO weights differ from feature extraction. Re-extract/retrain or explicitly allow mismatch.")
        if mode not in ("compare","replace"):
            raise ValueError("mode must be compare or replace")
        self.mode=mode
        self.config=FeatureConfig(**self.bundle["feature_config"])

    def refine(self,image,keypoints,yolo_class):
        if yolo_class not in range(4):
            raise ValueError("yolo_class must use CLASS_NAMES order 0..3")
        try:
            features,geometry,debug=extract_features(image,keypoints,self.config)
        except FeatureError as exc:
            return {"class_id":int(yolo_class),"class_name":CLASS_NAMES[yolo_class],
                    "source":"yolo_fallback","reason":str(exc),"yolo_class_id":int(yolo_class)},{}
        vector=feature_matrix([{"features":features}],self.bundle["feature_names"])
        estimator=self.bundle["estimator"]
        probability=estimator.predict_proba(vector)[0]
        cls=int(estimator.classes_[int(np.argmax(probability))])
        final=cls if self.mode=="replace" else int(yolo_class)
        return {"class_id":final,"class_name":CLASS_NAMES[final],
                "candidate_class_id":cls,"candidate_class_name":CLASS_NAMES[cls],
                "source":"post_classifier" if self.mode=="replace" else "yolo_compare",
                "yolo_class_id":int(yolo_class),"probabilities":{
                    CLASS_NAMES[int(c)]:float(p) for c,p in zip(estimator.classes_,probability)},
                "geometry":geometry,"variant":self.bundle["variant"]},debug


def command_predict(args):
    print('[1/5] Loading white-tape classifier...',flush=True)
    refiner=PoseRefiner(args.classifier,args.weights,args.allow_weight_mismatch,mode=args.mode)
    print('[2/5] Loading YOLO Pose...',flush=True)
    model=load_pose(args.weights,args.threads)
    print('[2/5] Models ready.',flush=True)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    source=str(args.source)
    is_image=Path(source).suffix.lower() in IMAGE_EXTENSIONS
    log=(out/"predictions.jsonl").open("w",encoding="utf-8")
    capture=None
    try:
        if is_image:
            image=cv2.imdecode(np.fromfile(source,np.uint8),cv2.IMREAD_COLOR)
            if image is None:raise ValueError(f"Unreadable image: {source}")
        else:
            camera=source.isdecimal()
            backend_name=getattr(args,'camera_backend','dshow' if os.name=='nt' else 'any')
            backend={'dshow':cv2.CAP_DSHOW,'msmf':cv2.CAP_MSMF,'any':cv2.CAP_ANY}[backend_name] if camera else cv2.CAP_ANY
            print(f'[3/5] Opening source {source}; backend={backend_name if camera else "file"}...',flush=True)
            capture=cv2.VideoCapture(int(source) if camera else source,backend)
            if not capture.isOpened():raise RuntimeError(f"Cannot open source {source}. Stop other camera programs, or change CAMERA_SOURCE / CAMERA_BACKEND.")
            if source.isdecimal():
                capture.set(cv2.CAP_PROP_FRAME_WIDTH,1920);capture.set(cv2.CAP_PROP_FRAME_HEIGHT,1080)
            print(f'[3/5] Opened: {capture.getBackendName()}, {capture.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{capture.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}.',flush=True)
            print('[4/5] Reading first frame...',flush=True)
        frame=0
        while True:
            if not is_image:
                ok,image=capture.read()
                if not ok or image is None:
                    if frame==0:raise RuntimeError(f'No first frame from source {source}. Check camera index and whether another process is using it.')
                    break
            if frame==0:
                print(f'[4/5] First frame ready: {image.shape[1]}x{image.shape[0]}.',flush=True)
                if args.show:
                    factor=min(1,1280/image.shape[1])
                    cv2.namedWindow('Loader four-state refinement',cv2.WINDOW_NORMAL)
                    cv2.imshow('Loader four-state refinement',cv2.resize(image,None,fx=factor,fy=factor))
                    if cv2.waitKey(1)&255 in [27,ord('q')]:break
                print('[5/5] Running first inference...',flush=True)
            result=model.predict(image,imgsz=refiner.bundle["imgsz"],conf=refiner.bundle["det_conf"],
                                 device=args.device,agnostic_nms=True,verbose=False)[0]
            rendered=image.copy();records=[]
            for detected in detections(result):
                refined,debug=refiner.refine(image,detected["keypoints"],detected["yolo_class"])
                records.append({**detected,**refined})
                rendered=debug_overlay(rendered,detected["keypoints"],debug)
                x1,y1,x2,y2=map(round,detected["bbox"])
                cv2.rectangle(rendered,(x1,y1),(x2,y2),(255,180,0),2)
                label=f"YOLO:{CLASS_NAMES[detected['yolo_class']]} POST:{refined.get('candidate_class_name','fallback')}"
                cv2.putText(rendered,label,(max(0,x1),max(20,y1-10)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),3)
                cv2.putText(rendered,label,(max(0,x1),max(20,y1-10)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
            log.write(json.dumps(json_safe({"frame":frame,"detections":records}),ensure_ascii=False,allow_nan=False)+"\n")
            log.flush()
            if frame==0:print('[5/5] Predictions ready. Q / Esc = exit.',flush=True)
            if is_image or frame==0:save_image(out/"preview.jpg",rendered)
            if args.show:
                factor=min(1,1280/rendered.shape[1])
                cv2.imshow("Loader four-state refinement",cv2.resize(rendered,None,fx=factor,fy=factor))
                if cv2.waitKey(0 if is_image else 1)&255 in [27,ord('q')]:break
                if cv2.getWindowProperty('Loader four-state refinement',cv2.WND_PROP_VISIBLE)<1:break
            frame+=1
            if is_image or (args.max_frames and frame>=args.max_frames):break
    finally:
        log.close()
        if capture:capture.release()
        if args.show:cv2.destroyAllWindows()
    print("Saved",out/"predictions.jsonl",flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest="command",required=True)
    x=sub.add_parser("extract",help="Read original ZIP, run YOLO, extract features; resumable")
    x.add_argument("--dataset",default=str(DEFAULT_ZIP));x.add_argument("--overlays",default=str(DEFAULT_OVERLAY))
    x.add_argument("--weights",default=str(DEFAULT_WEIGHTS));x.add_argument("--out",default=str(ROOT/"results"))
    x.add_argument("--imgsz",type=int,default=640);x.add_argument("--batch",type=int,default=8)
    x.add_argument("--det-conf",type=float,default=.25);x.add_argument("--device",default="cpu")
    x.add_argument("--threads",type=int,default=4);x.set_defaults(func=command_extract)
    x.add_argument("--shape-filter",help="Optional calibrated rotated-component filter JSON; use a separate --out")
    x=sub.add_parser("train",help="Compare ablations, run grouped CV, fit post-classifiers on original train only")
    x.add_argument("--out",default=str(ROOT/"results"));x.add_argument("--purge-seconds",type=float,default=60)
    x.set_defaults(func=command_train)
    x=sub.add_parser("predict",help="Image/video/camera; no vehicle-control interface")
    x.add_argument("--source",required=True);x.add_argument("--weights",default=str(DEFAULT_WEIGHTS))
    x.add_argument("--classifier",default=str(ROOT/"results"/"selected_classifier.joblib"))
    x.add_argument("--out",default=str(ROOT/"prediction"));x.add_argument("--device",default="cpu")
    x.add_argument("--threads",type=int,default=4);x.add_argument("--show",action="store_true")
    x.add_argument("--max-frames",type=int,default=0);x.add_argument("--allow-weight-mismatch",action="store_true")
    x.add_argument("--mode",choices=["compare","replace"],default="compare",
                   help="compare preserves YOLO final class and records candidate; replace uses post-classifier")
    x.add_argument('--camera-backend',choices=['dshow','msmf','any'],default='dshow' if os.name=='nt' else 'any')
    x.set_defaults(func=command_predict)
    return p


def main():
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
    args=parser().parse_args()
    if getattr(args,"batch",1)<1 or getattr(args,"threads",1)<1:
        raise ValueError("batch/threads must be positive")
    args.func(args)


if __name__=="__main__":
    main()
