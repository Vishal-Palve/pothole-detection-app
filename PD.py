# PD.py -- Streamlit app that supports laptop camera or phone IP camera stream
import cv2
import numpy as np
from ultralytics import YOLO
import streamlit as st
from PIL import Image
import time

# ================== Config ==================
MODEL_PATH = "best.pt"
USE_GPU = False  # set True if you have CUDA and ultralytics/torch configured

# Tunable inference params
INFER_CONF = 0.35
INFER_IOU = 0.45
INFER_IMGSZ = 640
MASK_THRESH = 0.45
MIN_AREA = 1000
SKIP_FRAMES = 3
MAX_DET = 100

# Common phone stream suffixes to try
PHONE_PATH_CANDIDATES = ["/video", "/shot.jpg", "/mjpeg", "/stream", ""]

# ================== Load model ==================
@st.cache_resource(show_spinner=False)
def load_model():
    model = YOLO(MODEL_PATH)
    if USE_GPU:
        try:
            model.to("cuda")
        except Exception:
            pass
    return model

model = load_model()
class_names = model.names

# ================== Globals ==================
cap = None
running = False

# ================== Frame processing (same robust code) ==================
def process_frame(img,
                  model,
                  class_names,
                  conf=INFER_CONF,
                  iou=INFER_IOU,
                  imgsz=INFER_IMGSZ,
                  mask_thresh=MASK_THRESH,
                  min_area=MIN_AREA,
                  max_det=MAX_DET):
    if img is None:
        return img
    try:
        results = model.predict(source=img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det)
    except Exception:
        return img
    if not results:
        return img
    r = results[0]
    frame_h, frame_w = img.shape[:2]
    masks_obj = getattr(r, "masks", None)
    boxes_obj = getattr(r, "boxes", None)

    if masks_obj is not None and boxes_obj is not None:
        try:
            masks_np = masks_obj.data.cpu().numpy()
        except Exception:
            masks_np = None

        if masks_np is not None:
            for i, box in enumerate(boxes_obj):
                if i >= masks_np.shape[0]:
                    break
                seg = masks_np[i]
                seg_resized = cv2.resize(seg, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
                bin_mask = (seg_resized >= mask_thresh).astype(np.uint8) * 255
                kernel = np.ones((5, 5), np.uint8)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel, iterations=1)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
                contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                cls_idx = None
                try:
                    cls_attr = getattr(box, "cls", None)
                    cls_idx = int(cls_attr.item()) if hasattr(cls_attr, "item") else int(cls_attr)
                except Exception:
                    cls_idx = None
                label = class_names[cls_idx] if (cls_idx is not None and cls_idx in class_names) else "pothole"
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < min_area:
                        continue
                    bx, by, bw_box, bh_box = cv2.boundingRect(cnt)
                    overlay = img.copy()
                    cv2.drawContours(overlay, [cnt], -1, (0, 0, 255), thickness=-1)
                    alpha = 0.25
                    img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
                    cv2.polylines(img, [cnt], True, (0, 0, 255), thickness=2)
                    cv2.rectangle(img, (bx, by - 22), (bx + 160, by), (0, 0, 255), -1)
                    cv2.putText(img, label, (bx + 6, by - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # draw bboxes for debugging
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

# ================== Camera control helpers ==================
def try_open_camera_index(idx, width=800, height=600, test_read=True):
    """Try to open a camera index, return cap if opened and readable else None."""
    cap_local = cv2.VideoCapture(idx)
    if not cap_local.isOpened():
        cap_local.release()
        return None
    cap_local.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap_local.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if test_read:
        ret, _ = cap_local.read()
        if not ret:
            cap_local.release()
            return None
    return cap_local

def try_open_phone_stream(base_url, width=800, height=600):
    """
    Try common phone stream suffixes and return a cv2.VideoCapture if one works.
    Expects base_url like "http://192.168.1.15:8080" or may already include path.
    """
    # ensure no trailing slash double
    base = base_url.rstrip("/")
    for suffix in PHONE_PATH_CANDIDATES:
        candidate = base + suffix
        cap_local = cv2.VideoCapture(candidate)
        if not cap_local.isOpened():
            cap_local.release()
            continue
        # test a frame
        ret, _ = cap_local.read()
        if ret:
            return cap_local, candidate
        cap_local.release()
    return None, None

def start_camera_with_mode(mode, phone_url=None):
    """
    mode: "Laptop" or "Phone"
    phone_url: base url like http://192.168.1.15:8080 (can be just IP:port)
    """
    global cap, running
    if running:
        st.warning("Camera already running.")
        return False

    cap = None
    if mode == "Laptop":
        # try indices 0..4
        for i in range(5):
            cap_try = try_open_camera_index(i)
            if cap_try is not None:
                cap = cap_try
                st.success(f"Laptop camera opened at index {i}")
                break
        if cap is None:
            st.error("Could not open laptop camera. Try different index or check permissions.")
            return False

    elif mode == "Phone":
        if not phone_url:
            st.error("Phone URL empty.")
            return False
        # try phone stream
        cap_try, used_url = try_open_phone_stream(phone_url)
        if cap_try is None:
            st.error("Could not open phone stream. Make sure phone and PC are on same Wi-Fi and the URL is correct.")
            st.info("Try these full URLs in your phone app (e.g., IP Webcam):\n" +
                    f"{phone_url}/video  ,  {phone_url}/shot.jpg  ,  {phone_url}/mjpeg")
            return False
        cap = cap_try
        st.success(f"Phone stream opened: {used_url}")

    if cap is None:
        st.error("Failed to open any camera.")
        return False

    running = True
    process_stream_blocking()  # blocking inside Streamlit action
    return True

def stop_camera():
    global running, cap
    if not running:
        st.warning("Camera not running.")
        return
    running = False
    try:
        if cap:
            cap.release()
    except Exception:
        pass
    cap = None
    st.info("Camera stopped.")

def process_stream_blocking():
    """Blocking loop that reads frames from global cap and displays them via Streamlit."""
    global running, cap
    if cap is None or not cap.isOpened():
        st.error("Camera not initialized or not opened.")
        running = False
        return

    stframe = st.empty()
    count = 0

    # tunables (could be exposed to UI)
    conf = INFER_CONF
    iou = INFER_IOU
    imgsz = INFER_IMGSZ
    mask_thresh = MASK_THRESH
    min_area = MIN_AREA
    max_det = MAX_DET

    while running:
        if cap is None:
            st.error("Camera lost.")
            running = False
            break

        ret, img = cap.read()
        if not ret or img is None:
            st.warning("Failed to grab frame. Trying to recover...")
            # attempt a quick recovery by reopening common indices (laptop) or sleeping briefly
            time.sleep(0.5)
            # continue; next iteration may succeed for IP streams
            continue

        count += 1
        if count % SKIP_FRAMES != 0:
            continue

        annotated = process_frame(img, model, class_names,
                                  conf=conf, iou=iou, imgsz=imgsz,
                                  mask_thresh=mask_thresh, min_area=min_area,
                                  max_det=max_det)
        # Convert BGR->RGB for Streamlit
        try:
            img_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        except Exception:
            img_rgb = annotated
        stframe.image(Image.fromarray(img_rgb), caption="Pothole Detection", use_column_width=True)

    # release when done
    try:
        if cap:
            cap.release()
    except Exception:
        pass
    cap = None

# ================== Streamlit UI ==================
try:
    icon = Image.open("pothole.png")
    st.set_page_config(page_title="Pothole Detection", page_icon=icon)
except Exception:
    st.set_page_config(page_title="Pothole Detection")

st.title("Pothole Detection (Laptop / Phone Camera)")
st.write("Choose camera source and click Start. Phone and PC must be on the same Wi-Fi for phone streaming.")

# Camera source selector
col_a, col_b = st.columns([3, 2])
with col_a:
    mode = st.selectbox("Camera source", options=["Laptop", "Phone"])

phone_url = ""
if mode == "Phone":
    # prefill with your provided IP
    phone_url = st.text_input("Phone base URL (e.g. http://192.168.1.15:8080)", value="http://192.168.1.15:8080")
    st.caption("Common paths tried automatically: /video, /shot.jpg, /mjpeg")

# Control buttons
col1, col2 = st.columns([3, 1])
with col1:
    if st.button("Start Camera"):
        start_camera_with_mode(mode, phone_url=phone_url)
with col2:
    if st.button("Stop Camera"):
        stop_camera()

st.write("If your phone stream isn't opening: ensure the phone app is running, the URL is correct, and both devices are on the same network.")
st.write("If using IP Webcam, open the app on phone and use the `video` URL shown by the app (often http://<ip>:8080/video).")
