from pathlib import Path
p=Path(__file__).parent/'calibrate_overhead.py'
s=p.read_text(encoding='utf-8')
s=s.replace("    p.add_argument('--camera', type=int, default=0)", """    p.add_argument('--camera', type=int, default=0)
    p.add_argument('--backend', choices=['msmf','dshow','v4l2','any'],
                   default='msmf' if sys.platform == 'win32' else 'v4l2' if sys.platform.startswith('linux') else 'any')
    p.add_argument('--fourcc', default='native', help='native (default), MJPG or YUY2')
    p.add_argument('--skip-camera-settings', action='store_true', help='Skip format and resolution setters')
    p.add_argument('--preview-only', action='store_true', help='Preview camera at native size; no calibration or saving')""")
start=s.index("    backend = cv2.CAP_DSHOW if sys.platform")
end=s.index("    result, clicked, status =", start)
s=s[:start]+'''    backends = dict(msmf=cv2.CAP_MSMF, dshow=cv2.CAP_DSHOW, v4l2=cv2.CAP_V4L2, any=cv2.CAP_ANY)
    if args.fourcc != 'native' and len(args.fourcc) != 4:
        p.error('--fourcc must be native or a four-character code')
    print(f'Opening camera index={args.camera}, backend={args.backend} ...', flush=True)
    cap = cv2.VideoCapture(args.camera, backends[args.backend])
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open camera {args.camera} with {args.backend}; try another --backend or --camera')
    try:
        print('Opened backend:', cap.getBackendName(), flush=True)
        if not args.skip_camera_settings and not args.preview_only:
            if args.fourcc != 'native':
                print('Setting FOURCC:', args.fourcc, flush=True)
                print('Accepted:', cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.fourcc)), flush=True)
            for name, prop, value in [('width',cv2.CAP_PROP_FRAME_WIDTH,requested[0]),
                                      ('height',cv2.CAP_PROP_FRAME_HEIGHT,requested[1])]:
                print(f'Setting {name}={value} ...', flush=True)
                print('Accepted:', cap.set(prop,value), flush=True)
        print('Reading frames ...', flush=True)
        if args.preview_only:
            preview = f'Camera {args.camera} / {args.backend} | q: quit'
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Camera read failed')
                h,w = frame.shape[:2]
                cv2.putText(frame,f'Camera {args.camera} | {args.backend} | {w}x{h} | PREVIEW ONLY',
                            (10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),2)
                cv2.imshow(preview,frame)
                if cv2.waitKey(1)&0xff == ord('q') or cv2.getWindowProperty(preview,cv2.WND_PROP_VISIBLE)<1:
                    break
            cap.release()
            cv2.destroyAllWindows()
            return
    except BaseException:
        cap.release()
        cv2.destroyAllWindows()
        raise
''' + s[end:]
s=s.replace("    data.update(getattr(args, 'layout_metadata', {}))", "    data.update(getattr(args, 'layout_metadata', {}))\n    data['camera_backend_requested'] = getattr(args, 'backend', 'unspecified')")
s=s.replace("    except (ValueError, KeyError, OSError, RuntimeError, cv2.error) as exc:", "    except KeyboardInterrupt:\n        raise SystemExit('Stopped by user. Last printed camera step shows where the driver was waiting.')\n    except (ValueError, KeyError, OSError, RuntimeError, cv2.error) as exc:")
p.write_text(s,encoding='utf-8')
