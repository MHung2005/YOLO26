from ultralytics import YOLO
import cv2
import torch
import torch.nn as nn
from torchvision import models, transforms
import os
from train_resnet import PersonNameClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

yolo_model = YOLO("yolo26n.pt")

class_names = sorted(os.listdir("data/train"))
num_classes = len(class_names)

classifier = PersonNameClassifier(num_classes).to(device)
classifier.load_state_dict(torch.load("person_classifier.pth", map_location=device))
classifier.eval()


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

results = yolo_model.predict(source="0", show=False, stream=True, conf=0.5)

for result in results:
    frame = result.orig_img
    boxes = result.boxes

    for box in boxes:
        conf = box.conf.item()
        cls = int(box.cls.item())
        
        if cls == 0: # tức là box đang để Person
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            #Crop ảnh
            person_img = frame[y1:y2, x1:x2]
            if person_img.size > 0:
                person_img_rgb = cv2.cvtColor(person_img, cv2.COLOR_BGR2RGB)
                x_tensor = transform(person_img_rgb).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = classifier(x_tensor) 
                    
                    pred_idx = torch.argmax(outputs, dim=1).item()
                    predict_name = class_names[pred_idx]
                    confidence = outputs[0][pred_idx].item()
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{predict_name} ({confidence:.2f})"

                    cv2.putText(frame, label, (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.9,
                            (0, 255, 0),
                            2)
    
    cv2.imshow("YOLO + ResNet - Hung Detection", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

cv2.destroyAllWindows()
