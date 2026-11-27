import torch
import torchvision
from torchvision import transforms, datasets
from torch import nn, optim

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

print("正在读取图片...")
dataset = datasets.ImageFolder("data", transform=transform)
loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)

model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 2)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

print("开始训练...")
for epoch in range(30):
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

torch.save(model.state_dict(), "tag_classifier_v3.pth")
print("训练完成！模型已保存为 tag_classifier_v3.pth")