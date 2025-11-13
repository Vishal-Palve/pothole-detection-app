import cv2
import numpy as np
from ultralytics import YOLO
import streamlit as st
from PIL import Image

# ================== Config ==================
MODEL_PATH = "best.pt"
USE_GPU = False  # set True if you have CUDA and want to use it

# Tunable inference params (adjust to reduce false positives / negatives)
INFER_CONF = 0.35
INFER_IOU = 0.45
INFER_IMGSZ = 640
MASK_THRESH = 0.45
MIN_AREA = 1000  # min contour area in pixels to accept as a detection
SKIP_FRAMES = 3  # process every SKIP_FRAMES-th frame

# ================== Load model ==================
model = YOLO(MODEL_PATH)
if USE_GPU:
    try:
        model.to("cuda")
    except Exception:
        # silently continue on CPU if GPU unavailable
        pass

class_names = model.names

# ================== Globals ==================
cap = None
running = False

# ================== Helper: process a single frame ==================
def process_frame(img,
                  model,
                  class_names,
                  conf=INFER_CONF,
                  iou=INFER_IOU,
                  imgsz=INFER_IMGSZ,
                  mask_thresh=MASK_THRESH,
                  min_area=MIN_AREA,
                  max_det=100):
    """
    Process a single BGR frame and return an annotated frame.
    Applies YOLO segmentation masks -> threshold -> morphology -> contours -> draw.
    """
    if img is None:
        return img

    # Run prediction
    try:
        results = model.predict(source=img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det)
    except Exception:
        # If prediction fails for some reason, return original image
        return img

    if not results:
        return img

    r = results[0]
    frame_h, frame_w = img.shape[:2]

    masks_obj = getattr(r, "masks", None)
    boxes_obj = getattr(r, "boxes", None)

    # Process segmentation masks if available
    if masks_obj is not None and boxes_obj is not None:
        # convert masks to numpy once (shape: N, Mh, Mw)
        try:
            masks_np = masks_obj.data.cpu().numpy()
        except Exception:
            masks_np = None

        if masks_np is not None:
            for i, box in enumerate(boxes_obj):
                if i >= masks_np.shape[0]:
                    break

                seg = masks_np[i]  # float mask 0..1
                # Resize mask to frame size
                seg_resized = cv2.resize(seg, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
                # Threshold to binary mask
                bin_mask = (seg_resized >= mask_thresh).astype(np.uint8) * 255

                # Morphological cleanup (remove small noise, fill holes)
                kernel = np.ones((5, 5), np.uint8)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

                # Find contours
                contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue

                # Safe class index extraction
                cls_idx = None
                try:
                    cls_attr = getattr(box, "cls", None)
                    cls_idx = int(cls_attr.item()) if hasattr(cls_attr, "item") else int(cls_attr)
                except Exception:
                    cls_idx = None

                label = class_names[cls_idx] if (cls_idx is not None and cls_idx in class_names) else "pothole"

                # Draw each contour if large enough
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < min_area:
                        continue

                    bx, by, bw_box, bh_box = cv2.boundingRect(cnt)

                    # translucent overlay to fill mask area
                    overlay = img.copy()
                    cv2.drawContours(overlay, [cnt], -1, (0, 0, 255), thickness=-1)
                    alpha = 0.25
                    img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

                    # outline and label
                    cv2.polylines(img, [cnt], True, (0, 0, 255), thickness=2)
                    cv2.rectangle(img, (bx, by - 22), (bx + 160, by), (0, 0, 255), -1)
                    cv2.putText(img, label, (bx + 6, by - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Optionally draw bounding boxes for visibility/debugging
    try:
        if boxes_obj is not None:
            for box in boxes_obj:
                xyxy = getattr(box, "xyxy", None)
                if xyxy is None:
                    continue
                coords = xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else np.array(xyxy)
                if coords is None or len(coords) == 0:
                    continue
                x1, y1, x2, y2 = map(int, coords[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                try:
                    cls_attr = getattr(box, "cls", None)
                    cls_idx = int(cls_attr.item()) if hasattr(cls_attr, "item") else int(cls_attr)
                    if cls_idx in class_names:
                        cv2.putText(img, class_names[cls_idx], (x1, y1 - 6),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                except Exception:
                    pass
    except Exception:
        pass

    return img

# ================== Camera control and stream ==================
def start_camera():
    global cap, running
    if running:
        st.warning("Camera is already running!")
        return

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
    running = True

    process_stream()  # blocking call (keeps stream open)

def process_stream():
    global running, cap
    if cap is None:
        st.error("Camera not initialized.")
        return

    stframe = st.empty()
    count = 0

    while running:
        ret, img = cap.read()
        if not ret:
            st.error("Failed to grab frame")
            break

        count += 1
        if count % SKIP_FRAMES != 0:
            continue

        annotated = process_frame(img, model, class_names,
                                  conf=INFER_CONF, iou=INFER_IOU, imgsz=INFER_IMGSZ,
                                  mask_thresh=MASK_THRESH, min_area=MIN_AREA)

        # Convert to RGB and show in Streamlit
        img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(img_rgb)
        stframe.image(frame_pil, caption="Real-time Pothole Detection", use_column_width=True)

def stop_camera():
    global running, cap
    if not running:
        st.warning("Camera is not running!")
        return

    running = False
    if cap:
        cap.release()
        cap = None

# ================== Streamlit UI ==================
# Try to load a local icon image (optional)
try:
    im = Image.open("pothole.png")
    st.set_page_config(page_title="Pothole Detection", page_icon=im)
except Exception:
    st.set_page_config(page_title="Pothole Detection")

st.title("Real-time Pothole Detection")
st.write("Click on 'Start Camera' to detect potholes in real-time using your system's camera and YOLO.")

col1, col2 = st.columns([4, 1])
with col1:
    if st.button("Start Camera", key="start_button"):
        start_camera()
with col2:
    if st.button("Stop Camera", key="stop_button"):
        stop_camera()
