import torch

tensor1 = torch.tensor([[1,2,3],[4,5,6]])
print(tensor1)
print(tensor1.dtype)
print(tensor1.shape)
print(tensor1.reshape(3,2))
print(tensor1.view(3,2))
print(tensor1.T)

print(tensor1 @ tensor1.T)


print(torch.cuda.is_available())