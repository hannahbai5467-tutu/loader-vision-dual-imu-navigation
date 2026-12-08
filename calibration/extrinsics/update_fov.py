from pathlib import Path
p=Path(__file__).parent/'calibrate_overhead.py'
s=p.read_text(encoding='utf-8')
s=s.replace("    p.add_argument('--preview-only',", "    p.add_argument('--camera-settings', action='store_true', help='Open driver property dialog (DirectShow only)')\n    p.add_argument('--zoom', type=float, help='Explicit driver zoom value; units/support are device-specific')\n    p.add_argument('--preview-only',")
s=s.replace('    if requested != size:', '    if requested != size and not args.preview_only:')
s=s.replace("        if not args.skip_camera_settings and not args.preview_only:", """        def report_camera(label):
            values = {name: cap.get(prop) for name,prop in [
                ('width',cv2.CAP_PROP_FRAME_WIDTH),('height',cv2.CAP_PROP_FRAME_HEIGHT),
                ('fps',cv2.CAP_PROP_FPS),('zoom',cv2.CAP_PROP_ZOOM)]}
            code = int(cap.get(cv2.CAP_PROP_FOURCC))
            values['fourcc'] = ''.join(chr((code >> (8*i)) & 255) for i in range(4))
            print(label, values, flush=True)
        report_camera('Initial camera properties:')
        if args.camera_settings:
            if args.backend != 'dshow':
                raise ValueError('--camera-settings requires --backend dshow')
            print('Opening driver properties; check Zoom / Pan / Tilt. Close dialog to continue.', flush=True)
            print('Dialog request accepted:', cap.set(cv2.CAP_PROP_SETTINGS, 0), flush=True)
        if args.zoom is not None:
            if not np.isfinite(args.zoom):
                raise ValueError('Zoom must be finite')
            print('Zoom request:', args.zoom, 'accepted:',cap.set(cv2.CAP_PROP_ZOOM,args.zoom), flush=True)
            print('Zoom readback:',cap.get(cv2.CAP_PROP_ZOOM), flush=True)
        configure = not args.preview_only or args.width is not None or args.height is not None or args.fourcc != 'native'
        if not args.skip_camera_settings and configure:""")
s=s.replace("        print('Reading frames ...', flush=True)", "        report_camera('Configured camera properties (zoom=0 may mean unsupported):')\n        print('Reading frames ...', flush=True)")
s=s.replace("                cv2.putText(frame,f'Camera", "                cv2.putText(frame,f'Camera")
s=s.replace("                     'IDs visible: ' +", "                     f'RAW {frame.shape[1]}x{frame.shape[0]} | {args.backend} | no software crop',\n                     'IDs visible: ' +")
p.write_text(s,encoding='utf-8')
