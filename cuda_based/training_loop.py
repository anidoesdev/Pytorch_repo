import torch
from nn import NeuralNetwork
from loader import train_loader
import torch.nn.functional as F

torch.manual_seed(123)
model = NeuralNetwork(num_inputs=2,num_outputs=2)

device = torch.device("cuda")

model.to(device)

optimizer = torch.optim.SGD(model.parameters(),lr=0.5)

num_epochs = 3

for epoch in range(num_epochs):
    model.train()
    
    for batch_idx, (features,labels) in enumerate(train_loader):
        features,labels = features.to(device), labels.to(device)
        logits = model(features)
        loss = F.cross_entropy(logits,labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Epoch: {epoch+1:03d}/{num_epochs:03d}"
              f" | Batch {batch_idx:03d}/{len(train_loader):03d}"
              f" | Train/Val Loss: {loss:.2f}")
    
    model.eval()
