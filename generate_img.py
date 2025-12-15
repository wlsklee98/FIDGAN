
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

DIM_G = int(64)  # Generator dimensionality
DIM_D = int(96)  # Critic dimensionality
DIM_Z =int(128)
num_cls = 10
BATCH_SIZE = 100

gen, critic = Generator(DIM_Z, DIM_G), Critic(DIM_D, num_cls= num_cls)

checkpoint = torch.load('./cp/fid2e-3_0000.pt')
gen.load_state_dict(checkpoint['gen_dict'])
critic.load_state_dict(checkpoint['critic_dict'])

gen.eval()
critic.eval()

gen_data = []
for i in range(int(50000/BATCH_SIZE)):
    label = torch.Tensor(np.random.randint(low=0, high=10, size=BATCH_SIZE))
    noise = torch.randn(BATCH_SIZE, DIM_Z)
    labels = one_hot_embedding(label, num_cls)
    fake_lr = gen(noise, labels)
    gen_data.append(fake_lr.detach().numpy())

gen_data = np.concatenate(gen_data, 0)
np.save('gen_images.npy', gen_data)