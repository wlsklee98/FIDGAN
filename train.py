# -*- coding: utf-8 -*-

import numpy as np
import torch, torchvision, torchsummaryX
import torch.nn as nn, torch.optim as optim
import torchvision.datasets as dsets, torchvision.transforms as transforms
import cv2
from torch.utils.data import DataLoader
#from torch.utils.tensorboard import SummaryWriter
from emb_real_batch import calculate_fid

import time
from tqdm import tqdm
from matplotlib import pyplot as plt

from torchvision.utils import save_image

from model import Generator, Critic
from utils import gradient_penalty, get_mobilenet_score, one_hot_embedding, weight_penalty


# For Device

CUDA                =       torch.cuda.is_available()
DEVICE              =       torch.device('cuda:0' if CUDA else 'cpu')
_SAVE_PATH          =       './cp/fid2e-3_0000.pt'
_LOAD_PATH          =       './cp/fid2e-3_0000.pt'

# H Params for Training
LOAD                =        False
DATASET_NAME        =     'cifar10'

BATCH_SIZE          =           64      # Critic batch size
LEARNING_RATE       =         2e-4
N_ITER              =         100000
N_CRITIC            =            5  # Critic steps per generator steps
NUM_EPOCHS          =         int(N_ITER/(50000/BATCH_SIZE) * N_CRITIC)
#NUM_EPOCHS          =         1000
LAMBDA_GP           =           10.
LAMBDA_FID           =           0.1
LIP_CONST           =          1.0
EPOCH_OFFSET        =            0

SCHEDULE_G, SCHEDULE_C = [int(NUM_EPOCHS/2)], [int(NUM_EPOCHS/2)]     # For Learning Rate Control


# H Params for Model


IMG_SIZE = 32 
OUTPUT_DIM = 3 * (IMG_SIZE ** 2)
GEN_BS_MULTIPLE = 2  # Generator batch size, as a multiple of BATCH_SIZE
DIM_G = int(64)  # Generator dimensionality
DIM_D = int(96)  # Critic dimensionality
DIM_Z =int(128)

NORMALIZATION_G, NORMALIZATION_D, NORMALIZATION_C = True, False, True  # Use batchnorm in generator, critic and classifier?
INCEPTION_FREQUENCY = 5000  # How frequently to calculate Inception score
STOP_ACC_CLASS = 1.1
EPS = 0.0001
IMG_HR = 1 # High Resolution Multiplier





if DATASET_NAME == 'LSUN':

    tf = transforms.Compose(
        [
         transforms.ToTensor(),
         transforms.CenterCrop(256),
         transforms.Resize(128),
        ] )

    train_set = torchvision.datasets.LSUN('/ssd2/LSUN', transform= tf)
    num_cls = 10

if DATASET_NAME == 'cifar10':
    
    tf = transforms.Compose(
    [
     transforms.ToTensor(),
     transforms.Resize(32),
     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ] )
    
    train_set = torchvision.datasets.CIFAR10(root='./CIFAR10', train=True, download=True, transform=tf)
    num_cls=10
  


# mobilenet = torchvision.models.mobilenet_v2(pretrained= True).to(DEVICE)
# mobilenet.eval()           # train or eval?
# p_y_list = []



gen, critic = Generator(DIM_Z, DIM_G).to(DEVICE), Critic(DIM_D, num_cls= num_cls).to(DEVICE)

# TEST & Parameter information print
torchsummaryX.summary(gen, torch.rand(BATCH_SIZE*GEN_BS_MULTIPLE, DIM_Z).to(DEVICE), torch.rand(BATCH_SIZE*GEN_BS_MULTIPLE, num_cls).to(DEVICE))
torchsummaryX.summary(critic, torch.rand(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE).to(DEVICE), torch.rand(BATCH_SIZE, num_cls).to(DEVICE))

lr_g_list, lr_c_list = [], []


if LOAD:
    checkpoint = torch.load(_LOAD_PATH)
    EPOCH_OFFSET = checkpoint['epoch']
    lr_g_list = checkpoint['lr_g_list']
    lr_c_list = checkpoint['lr_c_list']
    gen.load_state_dict(checkpoint['gen_dict'])
    critic.load_state_dict(checkpoint['critic_dict'])
    
    

train_loader = torch.utils.data.DataLoader(train_set, batch_size= BATCH_SIZE, shuffle= True, drop_last= True)


# Optimizers & LearningRate Schedulers
opt_g = optim.Adam(gen.parameters(), lr= LEARNING_RATE, betas= (0.0, 0.9))
opt_c = optim.Adam(critic.parameters(), lr= LEARNING_RATE, betas= (0.0, 0.9))
scheduler_g = torch.optim.lr_scheduler.MultiStepLR(opt_g, gamma= 0.5, milestones= SCHEDULE_G)
scheduler_c = torch.optim.lr_scheduler.MultiStepLR(opt_c, gamma= 0.5, milestones= SCHEDULE_C)

gen.train()
critic.train()



eclass=0
#writer_real = SummaryWriter(f"logs/cifar10/real")
#writer_fake = SummaryWriter(f"logs/cifar10/fake")
fixed_noise = torch.randn(100, DIM_Z).to(DEVICE)
fixed_label = one_hot_embedding(torch.Tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 10).to(DEVICE), num_cls, device=DEVICE)
#new
class_label =  one_hot_embedding(torch.Tensor([eclass] * 100).to(DEVICE), num_cls, device=DEVICE)
step = 0

real_IS = []

loss_FID=0.
for epoch in range(EPOCH_OFFSET, NUM_EPOCHS + EPOCH_OFFSET):

    loop = tqdm(train_loader)
    loop.set_description(f'Epoch [{epoch + 1}/{NUM_EPOCHS + EPOCH_OFFSET}]')
    prepare_fk_embs=[]
    for batch_idx, (real, label) in enumerate(loop):
        if batch_idx > 0:
            print(
                f'\nL_C: {loss_critic.item()}, L_G: {loss_gen.item()}, FID: {loss_FID.item()}')
        gen.eval()
        real, label = real.to(DEVICE), label.to(DEVICE)
        real[real>1.0] = 1.0
        real[real<-1.0] = -1.0
        labels = one_hot_embedding(label, num_cls, device=DEVICE)

        noise = torch.randn(BATCH_SIZE, DIM_Z).to(DEVICE)
        fake_lr = gen(noise, labels).detach()

        critic_real = critic(real.detach(), labels).squeeze()
        critic_fake = critic(fake_lr.detach(), labels).squeeze()

        #gp = gradient_penalty(critic, real.detach(), fake_lr.detach(), labels, k= LIP_CONST, device=DEVICE)

        # -(E[min(0, -K + D(x_real))] + E[min(0, -K - D(x_fake))]) + LAMBDA_GP * Gradient Panelty     --> -() For gradient descent
        loss_critic = (
                          (     torch.mean( torch.relu(LIP_CONST - critic_real))      # E[min(0, - Lip Const + D(x_real))]
                              + torch.mean( torch.relu(LIP_CONST + critic_fake))      # E[min(0, - Lip Const - D(x_fake))]
                          )
                      )
        #GP_loss = LAMBDA_GP * gp
        #loss_critic_total = loss_critic + GP_loss
        loss_critic_total = loss_critic
        critic.zero_grad()
        loss_critic_total.backward()
        opt_c.step()

        
        if batch_idx % N_CRITIC == 0:
            #size of noise is depend of DIM_Z=int(32)
            gen.train()
            noise = torch.randn(BATCH_SIZE*GEN_BS_MULTIPLE, DIM_Z).to(DEVICE)
            labels = one_hot_embedding(label, num_cls, device=DEVICE).repeat(GEN_BS_MULTIPLE,1)
            fake_lr = gen(noise, labels)
            #mobilenet_score is calculated by fake_lr
            fid_score=calculate_fid(fake_lr)

            gen_fake = critic(fake_lr, labels).squeeze()

            loss_FID = fid_score

            loss_gen = -torch.mean(gen_fake) + LAMBDA_FID*loss_FID
            gen.zero_grad()
            loss_gen.backward(retain_graph=True)
            opt_g.step()
            gen.eval()

        if batch_idx % 200 == 0:

            with torch.no_grad():
                gen.eval()
                fake = gen(fixed_noise, fixed_label)
                # take out (up to) 32 examples
                img_grid_real = torchvision.utils.make_grid(real[:32], normalize=True)
                img_grid_fake = torchvision.utils.make_grid(fake[:100], normalize=True, nrow = 10)

                torchvision.utils.save_image(img_grid_fake, f'./imgs/e{epoch}i{batch_idx}' + str(step) + '.png')

#                 writer_real.add_image("Real", img_grid_real, global_step=step)
#                 writer_fake.add_image("Fake", img_grid_fake, global_step=step)

            step += 1
            gen.train()
        
        
            
  
    lr_g_list.append(scheduler_g.get_last_lr()[0])
    lr_c_list.append(scheduler_c.get_last_lr()[0])
    scheduler_g.step()
    scheduler_c.step()
    
    torch.save({
        'gen_dict' : gen.state_dict(),
        'critic_dict' : critic.state_dict(),
        'epoch' : epoch + 1,
        'lr_g_list' : lr_g_list,
        'lr_c_list' : lr_c_list},
        _SAVE_PATH)


