import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#Dataset 
#Do dữ liệu train quá ít nên phải thực hiện làm giàu dữ liệu
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),        # Flip ngang 50%
    transforms.RandomVerticalFlip(p=0.2),         # Flip dọc 20%
    transforms.RandomRotation(25),                 # Xoay ±25 độ
    transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.8, 1.2)),  # Dịch, zoom
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),  # Thay đổi góc nhìn
    
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),  # Màu sắc
    transforms.RandomGrayscale(p=0.1),             
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),  
])

train_dataset = ImageFolder("data/train", transform=train_transform)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)

#Model
class PersonNameClassifier(nn.Module):
    def __init__(self):
        super(PersonNameClassifier, self).__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.features_engineering = nn.Sequential(*list(resnet.children())[:-1])
        self.classifier = nn.Sequential(
            nn.Linear(2048, 256),  
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 2),     # 2 output (Hung vs NotHung)
        )

    def forward(self, x):
        x = self.features_engineering(x)
        x = x.view(x.size(0), -1) #làm phằng 
        x = self.classifier(x)
        x = torch.softmax(x, dim=1) 
        return x

num_classes = len(train_dataset.classes) 
model = PersonNameClassifier(num_classes).to(device)
            
#Training
if __name__ == "__main__":
    criterion = nn.NLLLoss()  
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(30):  
        model.train()
        total_loss = 0
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images) 
        
            log_outputs = torch.log(outputs)
            
            loss = criterion(log_outputs, labels)  
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "person_classifier.pth")
    print("Đã lưu cấu hình của ResNet sau train")