
import numpy as np
import cv2
import os
import pickle
from PIL import Image
import torch, torchvision, torchsummaryX
import torch.nn as nn, torch.optim as optim
import torchvision.datasets as dsets, torchvision.transforms as transforms
from torch.utils.data import DataLoader

import time
from tqdm import tqdm
from matplotlib import pyplot as plt

from model import Generator, Critic
from utils import gradient_penalty, get_mobilenet_score, one_hot_embedding, weight_penalty

CUDA                =       torch.cuda.is_available()
DEVICE              =       torch.device('cuda:0' if CUDA else 'cpu')
mobilenet = torchvision.models.mobilenet_v2(pretrained= True).to(DEVICE)
mobilenet.eval()

tf_mb = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize(224),
        transforms.CenterCrop(224),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

train_set = torchvision.datasets.CIFAR10(root='./CIFAR10', train=True, download=True, transform=tf_mb)
train_loader = torch.utils.data.DataLoader(train_set, batch_size= 10, shuffle= True, drop_last= True)

#preprocess for mobilenet
preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class Identity(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, x):
        return x
mobilenet.classifier=Identity()    

print(mobilenet)

real_embs = []
for batch_idx, (real, label) in enumerate(train_loader):
    real_embs.append(mobilenet(real.to(DEVICE)).cpu().detach().numpy())

real_embs = np.concatenate(real_embs, 0)
real_mu = real_embs.mean(axis=0)
print(real_mu)
print(real_mu.size)
real_mu = torch.Tensor(real_mu).to(DEVICE)

def calculate_fid(fake_lr):
    fake_lr_rs = transforms.Resize(224)(fake_lr)
    fake_embs = mobilenet(fake_lr_rs)
    #real embs are already calculated outside of FID Class
    mu1 = real_mu
    mu2 = fake_embs.mean(axis=0)

    diff=(torch.square(mu1-mu2)).sum()
    return diff
