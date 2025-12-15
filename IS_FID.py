import torch, torchvision
import torchvision.datasets as dsets, torchvision.transforms as transforms
_ = torch.manual_seed(123)
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.fid import FrechetInceptionDistance
import numpy as np

inception = InceptionScore(splits=10)
fid = FrechetInceptionDistance()
'''  Real dataset IS
tf_is = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize(299),
        transforms.CenterCrop(299),
    ])


train_set = torchvision.datasets.CIFAR10(root='./CIFAR10', train=True, download=True, transform=tf_is)
train_loader = torch.utils.data.DataLoader(train_set, batch_size= 10, shuffle= True, drop_last= True)

for batch_idx, (real, label) in enumerate(train_loader):
    inception.update((real*255.).type(dtype=torch.uint8))

print(inception.compute())
'''


tf_fid_real = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize(299),
        transforms.CenterCrop(299),
    ])

tf_is = transforms.Compose(
    [
        transforms.Resize(299),
        transforms.CenterCrop(299),
    ])

gen_data = tf_is(torch.Tensor(np.load('gen_images.npy')))
print(gen_data.shape)
train_loader = torch.utils.data.DataLoader(gen_data, batch_size= 100, shuffle= True, drop_last= True)

train_set_cifar10 = torchvision.datasets.CIFAR10(root='./CIFAR10', train=True, download=True, transform=tf_fid_real)
train_loader_cifar10 = torch.utils.data.DataLoader(train_set_cifar10, batch_size= 100, shuffle= True, drop_last= True)

for batch_idx, (real, label) in enumerate(train_loader_cifar10):
    if batch_idx % 100 == 0:
        print(batch_idx)
    fid.update((real*255.).type(dtype=torch.uint8), real=True)
    fake = next(iter(train_loader))
    fid.update((((fake+1.)/2.)*255.).type(dtype=torch.uint8), real=False)

print("FID: ")
print(fid.compute())

train_loader = torch.utils.data.DataLoader(gen_data, batch_size= 100, shuffle= True, drop_last= True)
for batch_idx, fake in enumerate(train_loader):
    if batch_idx % 100 == 0:
        print(batch_idx)
    inception.update((((fake+1.)/2.)*255.).type(dtype=torch.uint8))

print("IS: ")
print(inception.compute())


