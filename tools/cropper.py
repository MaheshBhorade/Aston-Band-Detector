import cv2
import os
import yaml
import sys
import time

# Add parent dir to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def load_config(path="config/settings.yaml"):
    if not os.path.exists(path): path = "config/settings.yaml"
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def update_config_roi(ratios, config_path="config/settings.yaml"):
    config = load_config(config_path)
    config['roi']['x_start'] = float(round(ratios[0], 4))
    config['roi']['y_start'] = float(round(ratios[1], 4))
    config['roi']['x_end'] = float(round(ratios[2], 4))
    config['roi']['y_end'] = float(round(ratios[3], 4))
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    print(f"Config updated with new ROI: {ratios}")

def get_display_scale(frame, max_h=720):
    h, w = frame.shape[:2]
    return max_h / h if h > max_h else 1.0

def main():
    video_path = input("Enter path to large video file: ").strip('"')
    if not os.path.exists(video_path):
        print(f"Error: Video not found at {video_path}")
        return

    config = load_config()
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps > 100: fps = 25
    H, W = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    print(f"\nVideo loaded: {W}x{H} @ {fps:.2f}fps")
    print("\n--- SURGICAL CROPPER ---")
    print("1. Use the slider to find an ad.")
    print("2. Press '[' to mark the START (Select ROI the first time).")
    print("3. Press ']' to mark the END.")
    print("4. Press 'Q' to finish and export.")
    
    cv2.namedWindow("Video Player", cv2.WINDOW_NORMAL)
    cv2.createTrackbar("Pos", "Video Player", 0, total_frames, lambda x: None)
    
    segments = []
    current_start = None
    playing = False
    current_pos = 0
    roi = None 
    scale = 1.0

    while True:
        if playing:
            current_pos += 1
            if current_pos >= total_frames:
                playing = False
                current_pos = total_frames - 1
            cv2.setTrackbarPos("Pos", "Video Player", current_pos)
        else:
            current_pos = cv2.getTrackbarPos("Pos", "Video Player")

        cap.set(cv2.CAP_PROP_POS_FRAMES, current_pos)
        ret, frame = cap.read()
        if not ret: break
        
        scale = get_display_scale(frame)
        disp_w, disp_h = int(W*scale), int(H*scale)
        disp = cv2.resize(frame, (disp_w, disp_h))
        
        # UI
        timestamp = time.strftime('%H:%M:%S', time.gmtime(current_pos / fps))
        cv2.putText(disp, f"Time: {timestamp}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if roi:
            rx, ry, rw, rh = [int(v * scale) for v in [roi[0], roi[1], roi[2], roi[3]]]
            cv2.rectangle(disp, (rx, ry), (rx+rw, ry+rh), (0, 255, 0), 2)

        if current_start is not None:
            cv2.putText(disp, ">>> START MARKED <<<", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        cv2.imshow("Video Player", disp)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' '):
            playing = not playing
        elif key == ord('['):
            current_start = current_pos
            if roi is None:
                print("\n[!] Please select the Aston Band area in the new window...")
                sel_roi = cv2.selectROI("Snip ROI", disp, False)
                cv2.destroyWindow("Snip ROI")
                if sel_roi != (0, 0, 0, 0):
                    roi = [int(v / scale) for v in sel_roi]
                    # Boundary check
                    roi[0] = max(0, min(roi[0], W-1))
                    roi[1] = max(0, min(roi[1], H-1))
                    roi[2] = min(roi[2], W - roi[0])
                    roi[3] = min(roi[3], H - roi[1])
                    print(f"ROI locked: {roi}")
                    # Save ratios to config
                    ratios = [roi[0]/W, roi[1]/H, (roi[0]+roi[2])/W, (roi[1]+roi[3])/H]
                    update_config_roi(ratios)
            print(f"Start marked at {timestamp}")
        elif key == ord(']'):
            if current_start is not None:
                segments.append((current_start, current_pos))
                print(f"End marked at {timestamp}")
                current_start = None
        elif key == ord('d'):
            current_pos = min(total_frames - 1, current_pos + int(fps))
            cv2.setTrackbarPos("Pos", "Video Player", current_pos)
        elif key == ord('a'):
            current_pos = max(0, current_pos - int(fps))
            cv2.setTrackbarPos("Pos", "Video Player", current_pos)
        
    cv2.destroyAllWindows()

    if not segments or not roi:
        print("No segments marked or no ROI selected.")
        cap.release()
        return

    output_dir = os.path.abspath("prototypes/clipped_videos")
    os.makedirs(output_dir, exist_ok=True)
    rx, ry, rw, rh = roi
    
    print(f"\n[STEP 3] Saving {len(segments)} segments to {output_dir}...")
    
    # We use OpenCV VideoWriter to avoid FFmpeg encoder issues
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Standard MP4 codec
    
    for i, (start_f, end_f) in enumerate(segments):
        output_file = os.path.join(output_dir, f"clip_{i:03d}.mp4")
        out = cv2.VideoWriter(output_file, fourcc, fps, (rw, rh))
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        for f_idx in range(start_f, end_f + 1):
            ret, frame = cap.read()
            if not ret: break
            
            # Crop to ROI
            crop = frame[ry:ry+rh, rx:rx+rw]
            out.write(crop)
            
        out.release()
        print(f"Saved: clip_{i:03d}.mp4")

    cap.release()
    print("\nAll videos saved successfully! Now run 'ingest_aston.py'.")

if __name__ == "__main__":
    main()
