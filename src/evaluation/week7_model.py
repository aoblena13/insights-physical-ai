
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader
from PIL import Image

from week7_dataset import RobotImageDataset


# ==========================================
# PART 1: BUILD THE MODEL
# ==========================================

# Load pretrained ResNet18
model = resnet18(weights=ResNet18_Weights.DEFAULT)

# Freeze all pretrained layers
for parameter in model.parameters():
    parameter.requires_grad = False

# Replace the classification layer with XYZ regression
model.fc = nn.Sequential(
    nn.Linear(512, 128),
    nn.ReLU(),
    nn.Linear(128, 3)
)

# Count trainable parameters
trainable = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", trainable)
print("Model output layer:")
print(model.fc)


# ==========================================
# PART 2: TEST ONE IMAGE
# ==========================================

image = Image.open(
    "results/week7/images/train/episode_002/step_001.png"
).convert("RGB")

preprocess = ResNet18_Weights.DEFAULT.transforms()
input_tensor = preprocess(image).unsqueeze(0)

model.eval()

with torch.no_grad():
    prediction = model(input_tensor)

print("\nInput shape:", input_tensor.shape)
print("Prediction shape:", prediction.shape)
print("Predicted XYZ:", prediction[0].tolist())


# ==========================================
# PART 3: LOAD ONE TRAINING BATCH
# ==========================================

dataset = RobotImageDataset("train")
loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

images, correct_xyz = next(iter(loader))


# ==========================================
# PART 4: CALCULATE LOSS BEFORE TRAINING
# ==========================================

# Predict XYZ for all 16 images
with torch.no_grad():
    predicted_xyz = model(images)

# Calculate Mean Squared Error
loss_function = nn.MSELoss()
loss = loss_function(predicted_xyz, correct_xyz)

print("\nBatch predictions:", predicted_xyz.shape)
print("First prediction:", predicted_xyz[0].tolist())
print("Correct XYZ:", correct_xyz[0].tolist())
print("Batch MSE loss:", loss.item())

# ==========================================
# PART 5: PERFORM ONE TRAINING UPDATE
# ==========================================

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

# Calculate loss with gradient tracking enabled
predicted_xyz = model(images)
loss_before = loss_function(predicted_xyz, correct_xyz)

# Update the regression network
optimizer.zero_grad()
loss_before.backward()
optimizer.step()

# Check the loss on the same batch afterward
with torch.no_grad():
    new_predictions = model(images)
    loss_after = loss_function(new_predictions, correct_xyz)

print("\nLoss before update:", loss_before.item())
print("Loss after update:", loss_after.item())