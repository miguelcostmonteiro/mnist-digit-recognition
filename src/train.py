import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
from torch.optim.lr_scheduler import StepLR
from model import DigitCNN

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# Hyperparameters
batch_size = 64
learning_rate = 0.001
epochs = 10
early_stop_patience = 3

# Data Augmentation for training
transform_train = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, shear=10, scale=(0.8,1.2)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Datasets
trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform_train)
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform_test)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False)

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model, optimizer, loss, scheduler
model = DigitCNN().to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()
scheduler = StepLR(optimizer, step_size=3, gamma=0.5)

# Training
train_losses = []
train_accuracies = []
best_accuracy = 0
no_improve_epochs = 0

for epoch in range(epochs):
    running_loss = 0.0
    correct, total = 0, 0
    model.train()
    
    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(trainloader)
    epoch_acc = 100 * correct / total
    train_losses.append(epoch_loss)
    train_accuracies.append(epoch_acc)
    
    # Evaluate on test set
    model.eval()
    correct_test, total_test = 0, 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()
    test_accuracy = 100 * correct_test / total_test
    
    # Save best model
    if test_accuracy > best_accuracy:
        best_accuracy = test_accuracy
        torch.save(model.state_dict(), "results/best_digit_cnn.pth")
        print(f"✅ Epoch {epoch+1}: New best model saved with accuracy {best_accuracy:.2f}%")
        no_improve_epochs = 0
    else:
        no_improve_epochs += 1
    
    print(f"Epoch {epoch+1} | Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}% | Test Acc: {test_accuracy:.2f}%")
    
    # Early stopping
    if no_improve_epochs >= early_stop_patience:
        print(f"⚠️ Early stopping triggered at epoch {epoch+1}")
        break
    
    # Step scheduler
    scheduler.step()

# Save final training metrics plot
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(range(1,len(train_losses)+1), train_losses, marker='o')
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1,2,2)
plt.plot(range(1,len(train_accuracies)+1), train_accuracies, marker='o', color='orange')
plt.title("Training Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.tight_layout()
plt.savefig("results/training_metrics.png")
plt.close()
