import cv2
import numpy as np
from ultralytics import YOLO
import streamlit as st
from PIL import Image

# ========== Config / Model ==========
MODEL_PATH = "best.pt"
USE_GPU = False  # set True if you want to use CUDA and have GPU available

# Load the YOLO model
model = YOLO(MODEL_PATH)
if USE_GPU:
    try:
        model.to("cuda")
    except Exception:
        # If GPU not available, just continue on CPU
        pass

class_names = model.names

# ========== Globals ==========
cap = None
running = False

# ========== Helper: frame processing ==========
def process_frame(img, model, class_names,
                  conf=0.35, iou=0.45, imgsz=640,
                  mask_thresh=0.45, min_area=1000, max_det=100):
    """
    Process a single BGR frame, run YOLO segmentation/detection and return annotated frame.
    - img: BGR numpy array
    - returns: annotated BGR numpy array
    """
    # Safety: if img is None, return as-is
    if img is None:
        return img

    # Run model prediction (tunable)
    results = model.predict(source=img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det)
    if not results:
        return img

    r = results[0]  # first (and only) result for this single image
    frame_h, frame_w = img.shape[:2]

    # Get masks and boxes if available
    masks_obj = getattr(r, "masks", None)
    boxes_obj = getattr(r, "boxes", None)

    # Process segmentation masks (if present)
    if masks_obj is not None and boxes_obj is not None:
        # Convert mask tensor to numpy once: shape (N, Mh, Mw)
        try:
            masks_np = masks_obj.data.cpu().numpy()
        except Exception:
            # If conversion fails, skip mask processing
            masks_np = None

        if masks_np is not None:
            # Iterate over boxes and masks together
            for i, box in enumerate(boxes_obj):
                if i >= masks_np.shape[0]:
                    # Safety check
                    break

                seg = masks_np[i]  # float mask (0..1)

                # Resize mask to match frame
                seg_resized = cv2.resize(seg, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)

                # Threshold to binary mask (0 or 255)
                bin_mask = (seg_resized >= mask_thresh).astype(np.uint8) * 255

                # Morphological operations to remove small noise & close holes
                kernel = np.ones((5, 5), np.uint8)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

                # Find contours from binary mask
                contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue

                # Safe class extraction
                cls_idx = None
                try:
                    cls_attr = getattr(box, "cls", None)
                    if cls_attr is not None:
                        cls_idx = int(cls_attr.item()) if hasattr(cls_attr, "item") else int(cls_attr)
                except Exception:
                    cls_idx = None

                label = class_names[cls_idx] if (cls_idx is not None and cls_idx in class_names) else "object"

                # Draw contours and labels (filter small areas)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < min_area:
                        continue

                    # bounding rect for label placement
                    bx, by, bw_box, bh_box = cv2.boundingRect(cnt)

                    # translucent overlay fill for mask
                    overlay = img.copy()
                    cv2.drawContours(overlay, [cnt], -1, (0, 0, 255), thickness=-1)
                    alpha = 0.25
                    img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

                    # contour outline
                    cv2.polylines(img, [cnt], True, (0, 0, 255), thickness=2)

                    # label background and text
                    label_text = f"{label}"
                    text_w = 150
                    cv2.rectangle(img, (bx, by - 22), (bx + text_w, by), (0, 0, 255), -1)
                    cv2.putText(img, label_text, (bx + 4, by - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Optionally draw bounding boxes for all detections (useful for debugging)
    try:
        if boxes_obj is not None:
            for box in boxes_obj:
                xyxy = getattr(box, "xyxy", None)
                if xyxy is None:
                    continue
                # xyxy may be a tensor or array
                coords = xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else np.array(xyxy)
                if coords is None or len(coords) == 0:
                    continue
                x1, y1, x2, y2 = map(int, coords[0])
                # Draw box and class label
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                try:
                    cls_attr = getattr(box, "cls", None)
                    cls_idx = int(cls_attr.item()) if hasattr(cls_attr, "item") else int(cls_attr)
                    label = class_names[cls_idx] if cls_idx in class_names else None
                    if label:
                        cv2.putText(img, label, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                except Exception:
                    pass
    except Exception:
        pass

    return img

# ========== Camera start/stop and processing ==========
def start_camera():
    global cap, running
    if running:
        st.warning("Camera is already running!")
        return

    # Use the system's camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
    running = True

    process_stream()  # Process the camera stream (blocking)

def process_stream():
    """
    Blocking loop that reads frames from global cap and displays via Streamlit.
    """
    global running, cap
    count = 0
    stframe = st.empty()  # Placeholder for displaying frames

    # Tunable parameters for inference
    conf = 0.35
    iou = 0.45
    imgsz = 640
    mask_thresh = 0.45
    min_area = 1000

    while running:
        if cap is None:
            st.error("Camera device not initialized.")
            break

        ret, img = cap.read()
        if not ret:
            st.error("Failed to grab frame")
            break

        count += 1
        if count % 3 != 0:  # Skip frames to process every third frame
            continue

        # Process frame (handles segmentation and boxes)
        annotated = process_frame(img, model, class_names,
                                  conf=conf, iou=iou, imgsz=imgsz,
                                  mask_thresh=mask_thresh, min_area=min_area)

        # Convert BGR to RGB for display
        img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(img_rgb)

        # Display the frame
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

# ========== Streamlit UI ==========
# Loading Image using PIL (for page icon)
try:
    im = Image.open("pothole.png")
except Exception:
    im = None

if im is not None:
    st.set_page_config(page_title="Pothole Detection", page_icon=im)
else:
    st.set_page_config(page_title="Pothole Detection")

st.title("Real-time Pothole Detection")
st.write("Click on 'Start Camera' to detect potholes in real-time using your system's camera and machine learning with YOLO.")

# Start/Stop buttons
col1, col2 = st.columns([4, 1])

with col1:
    if st.button("Start Camera", key="start_button"):
        start_camera()

with col2:
    if st.button("Stop Camera", key="stop_button"):
        stop_camera()

st.write("Or upload a video to analyze for potholes.")

# Video upload functionality
uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])
if uploaded_video is not None:
    # Convert the uploaded file to a temporary file OpenCV can read
    tfile = uploaded_video.read()
    temp_path = "temp_video.mp4"
    with open(temp_path, "wb") as f:
        f.write(tfile)

    # Process the uploaded video
    video_capture = cv2.VideoCapture(temp_path)
    stframe = st.empty()  # Placeholder for displaying frames
    count = 0

    # Tunable params (same as camera)
    conf = 0.35
    iou = 0.45
    imgsz = 640
    mask_thresh = 0.45
    min_area = 1000

    while True:
        ret, img = video_capture.read()
        if not ret:
            st.warning("Failed to grab frame from the video or video ended.")
            break

        count += 1
        if count % 3 != 0:  # Skip frames to process every third frame
            continue

        annotated = process_frame(img, model, class_names,
                                  conf=conf, iou=iou, imgsz=imgsz,
                                  mask_thresh=mask_thresh, min_area=min_area)

        # Convert and show
        img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_pil = Image.fromarray(img_rgb)
        stframe.image(frame_pil, caption="Pothole Detection from Uploaded Video", use_column_width=True)

    video_capture.release()
