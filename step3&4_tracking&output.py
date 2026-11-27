from ultralytics import YOLO
import torch
import torchvision
from torchvision import transforms
from torch import nn
import cv2
import pandas as pd
from PIL import Image
import os

print("1. 正在加载模型...")
yolo = YOLO("yolov8n.pt")

classifier = torchvision.models.resnet18(weights=None)
classifier.fc = nn.Linear(classifier.fc.in_features, 2)
classifier.load_state_dict(torch.load("tag_classifier_v3.pth", map_location="cpu"))
classifier.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

print("2. 正在打开视频...")
cap = cv2.VideoCapture("sample.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out_filename = "final_output_v3.mp4"
csv_filename = "staff_frames_v3.csv"

if os.path.exists(out_filename):
    try:
        os.remove(out_filename)
    except:
        pass

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(out_filename, fourcc, fps, (width, height))

records = []
frame_id = 0
tracking_memory = {}

print("3. 开始逐帧处理视频（正在生成视频...）")

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    if frame_id % 100 == 0:
        print(f"--> 正在处理第 {frame_id} 帧...")

    # 使用 YOLO 的追踪功能
    results = yolo.track(frame, persist=True, classes=[0], verbose=False) 
    boxes = results[0].boxes
    confirmed_staff_centers = []

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w = x2 - x1
            h = y2 - y1
            
            if w < 30 or h < 60 or w > h * 1.2:
                continue
                
            top_y = y1 + int(h * 0.20)
            bottom_y = y1 + int(h * 0.60)
            left_x = x1 + int(w * 0.10)
            right_x = x2 - int(w * 0.10)
            
            roi = frame[top_y:bottom_y, left_x:right_x]
            if roi.size == 0:
                continue

            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            img = transform(Image.fromarray(roi_rgb)).unsqueeze(0)

            with torch.no_grad():
                outputs = classifier(img)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                staff_prob = probabilities[0][1].item()

                if box.id is not None:
                    person_id = int(box.id[0])
                else:
                    cx_temp = (x1 + x2) // 2
                    cy_temp = (y1 + y2) // 2
                    person_id = f"{cx_temp}_{cy_temp}"
                
                if person_id not in tracking_memory:
                    tracking_memory[person_id] = []
                tracking_memory[person_id].append(staff_prob)
                
                if len(tracking_memory[person_id]) > 5:
                    tracking_memory[person_id].pop(0)
                    
                avg_prob = sum(tracking_memory[person_id]) / len(tracking_memory[person_id])
                
                if avg_prob > 0.90:
                    label = "staff"
                else:
                    label = "non_staff"
                    
                cx_temp = (x1 + x2) // 2
                cy_temp = (y1 + y2) // 2

            if label == "staff":
                is_overlapping = False
                for (ex, ey) in confirmed_staff_centers:
                    if abs(cx_temp - ex) < 60 and abs(cy_temp - ey) < 120:
                        is_overlapping = True
                        break
                
                if not is_overlapping:
                    confirmed_staff_centers.append((cx_temp, cy_temp))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    text = f"STAFF: {avg_prob:.2f}"
                    cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    records.append({"frame": frame_id, "x": cx_temp, "y": cy_temp})
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
                text = f"{avg_prob:.2f}"
                cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    out.write(frame)
    frame_id += 1

cap.release()
out.release()

df = pd.DataFrame(records)
df.to_csv(csv_filename, index=False)
print(f"全部完成！视频保存在: {out_filename}")
print(f"坐标保存在: {csv_filename}")