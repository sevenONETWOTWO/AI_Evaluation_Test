from ultralytics import YOLO
import cv2
import os

os.makedirs("data/staff", exist_ok=True)
os.makedirs("data/non_staff", exist_ok=True)

print("正在加载模型...")
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("sample.mp4")

count = 0
print("电脑正在抠图（截取胸口部位），请稍等...")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    if count % 15 == 0:
        results = model(frame, verbose=False)
        boxes = results[0].boxes
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            w = x2 - x1
            h = y2 - y1
            
            if w < 30 or h < 60:
                continue

            top_y = y1 + int(h * 0.20)
            bottom_y = y1 + int(h * 0.60)
            
            left_x = x1 + int(w * 0.10)
            right_x = x2 - int(w * 0.10)
            
            roi = frame[top_y:bottom_y, left_x:right_x]
            
            if roi.size > 0:
                cv2.imwrite(f"data/crop_{count}_{i}.jpg", roi)
    count += 1

print("抠图完成！请去 data 文件夹里进行分拣。")