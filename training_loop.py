import torch.nn.functional as F
import torch
from multi_layer_nn import NeuralNetwork
from efficient_loader import train_loader, X_train, y_train
from compute_accuracy import compute_accuracy

torch.manual_seed(123)
model = NeuralNetwork(num_inputs=2,num_outputs=2)
optimizer = torch.optim.SGD(model.parameters(),lr=0.5)

num_epochs = 3

for epoch in range(num_epochs):
    model.train()
    for batch_idx, (features, labels) in enumerate(train_loader):
        logits = model(features)

        loss = F.cross_entropy(logits, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print(f"Epoch: {epoch+1:03d}/{num_epochs}"
              f"| Batch {batch_idx:03d}/{len(train_loader):03d}" 
              f"| Train/Val Loss: {loss:.2f}")
    
    model.eval()
    with torch.no_grad():
        outputs = model(X_train)
    print(outputs)

torch.set_printoptions(sci_mode=False)
probas = torch.softmax(outputs, dim=1)
print(probas)

predictions = torch.argmax(probas, dim=1) #can be applied to outputs also
print(predictions)

print(predictions == y_train)

print(torch.sum(predictions==y_train))

print(compute_accuracy(model,train_loader))

torch.save(model.state_dict(),"model.pth")

model = NeuralNetwork(2,2)
model.load_state_dict(torch.load("model.pth",weights_only=True))



    
