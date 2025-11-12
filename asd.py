import cv2
import torch
import torchvision.transforms as T
import numpy as np
import time
from torchvision.models.detection import fasterrcnn_resnet50_fpn

# ===== ตั้งค่าอุปกรณ์ =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ===== โหลดโมเดลตรวจจับวัตถุ (Pretrained บน COCO) =====
model = fasterrcnn_resnet50_fpn(weights="COCO_V1")  # ✅ ใช้วิธีใหม่แทน torch.hub.load
model.to(device)
model.eval()

# ===== รายชื่อคลาสของ COCO =====
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter',
    'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
    'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
    'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog',
    'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
    'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
    'teddy bear', 'hair drier', 'toothbrush'
]

# ===== คลาสที่เราสนใจ =====
TARGET_CLASSES = {'car', 'truck', 'bus', 'motorcycle'}

# ===== ฟังก์ชันเตรียมภาพ =====
transform = T.Compose([
    T.ToTensor(),
])

# ===== ฟังก์ชันตรวจจับรถ =====
def detect(frame, score_threshold=0.5):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = transform(img).to(device)

    with torch.no_grad():
        outputs = model([img_tensor])

    outputs = outputs[0]
    boxes = outputs['boxes'].cpu().numpy()
    labels = outputs['labels'].cpu().numpy()
    scores = outputs['scores'].cpu().numpy()

    results = []
    for box, label, score in zip(boxes, labels, scores):
        # ✅ ป้องกัน IndexError (บาง label เกินขอบเขต)
        if 0 <= label < len(COCO_INSTANCE_CATEGORY_NAMES):
            class_name = COCO_INSTANCE_CATEGORY_NAMES[label]
        else:
            continue

        if score >= score_threshold and class_name in TARGET_CLASSES:
            results.append({
                'box': box.astype(int),
                'label': class_name,
                'score': float(score)
            })
    return results

# ===== ฟังก์ชันวาดกรอบผลลัพธ์ =====
def draw_results(frame, results):
    for res in results:
        x1, y1, x2, y2 = res['box']
        label = res['label']
        score = res['score']
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label}: {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(frame, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1, cv2.LINE_AA)

# ===== Main Loop =====
def main():
    cap = cv2.VideoCapture(0)  # ใช้กล้องตัวหลัก
    if not cap.isOpened():
        print("❌ ไม่สามารถเปิดกล้องได้ ลองเปลี่ยนหมายเลขกล้อง (0 → 1)")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("❌ ยังเปิดกล้องไม่ได้เลยครับ 😢")
            return

    score_threshold = 0.6
    skip_frames = 2   # ✅ ตรวจทุก 2 เฟรม เพื่อลดภาระ CPU
    frame_count = 0
    fps_avg = 0
    t0 = time.time()

    print("กด 'q' เพื่อออกจากโปรแกรม")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ รับเฟรมจากกล้องไม่สำเร็จ")
            break

        frame_count += 1
        results = []

        # ตรวจจับทุก skip_frames เฟรม
        if frame_count % skip_frames == 0:
            results = detect(frame, score_threshold)

        draw_results(frame, results)

        # คำนวณ FPS
        t1 = time.time()
        fps = 1.0 / (t1 - t0) if (t1 - t0) > 1e-6 else 0.0
        t0 = t1
        fps_avg = 0.9 * fps_avg + 0.1 * fps if fps_avg else fps
        cv2.putText(frame, f"FPS: {fps_avg:.1f}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        cv2.imshow("🚗 Car Detection (press q to quit)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite("snapshot_detected.jpg", frame)
            print("📸 บันทึก snapshot_detected.jpg แล้ว")

    cap.release()
    cv2.destroyAllWindows()
    input("กด Enter เพื่อปิดโปรแกรม...")  # ✅ ป้องกันหน้าต่างปิดทันที

# ===== เริ่มโปรแกรม =====
if __name__ == "__main__":
    main()
