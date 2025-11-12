from ultralytics import YOLO
import cv2

# โหลดโมเดล (ใช้โมเดลเบาๆ ได้)
model = YOLO("yolov8n.pt")

# เปิดกล้อง (0 = webcam หรือใส่ชื่อไฟล์/URL ได้)
cap = cv2.VideoCapture(0)

target_id = None  # ID รถที่ล็อกไว้
TARGET_CLASSES = ["car", "truck", "bus", "motorcycle"]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ตรวจจับและติดตาม
    results = model.track(frame, persist=True, classes=[2, 3, 5, 7])  # COCO: car, motorcycle, bus, truck
    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            name = model.names[cls]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ดึง ID ของแต่ละคัน (ถ้ามี)
            obj_id = None
            if hasattr(box, "id") and box.id is not None:
                obj_id = int(box.id[0])

            # --- กำหนดเป้าหมายคันเดียว ---
            if target_id is None and name in TARGET_CLASSES:
                target_id = obj_id  # เจอคันแรก -> ล็อกเป้าหมาย
                print(f"🎯 Locked target ID: {target_id}")

            # วาดเฉพาะรถคันเดียว (ที่ล็อกไว้)
            if obj_id == target_id:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
                cv2.putText(frame, f"Target {name} ID:{obj_id}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            else:
                # ซ่อนคันอื่น หรือแสดงเบาๆ
                cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    cv2.imshow("Single Car Tracking", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        target_id = None  # รีเซ็ตเพื่อจับคันใหม่

cap.release()
cv2.destroyAllWindows()
