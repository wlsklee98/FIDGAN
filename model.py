# -*- coding: utf-8 -*-


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.spectral_norm as spectral_norm

from utils import CondBatchNorm2d, init_weights

num_cls = 10

class ResidualBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, batch_norm= True, spec_norm= False, resample= None):
        super(ResidualBlock, self).__init__()
                
        # (Normalization) - Activation - Convolution -(Normalization) - Activation - Convolution
        layers = []

        self.batch_norm = batch_norm

        self.conv1, self.conv2, self.shortcut = self._make_conv_layer(in_channels, out_channels, kernel_size, stride, padding, batch_norm, spec_norm, resample)
        self.conv1.apply(init_weights)
        self.conv2.apply(init_weights)
        self.shortcut.apply(init_weights)
        '''
        if batch_norm:
            layers.append(CondBatchNorm2d(in_channels))
        layers.append(nn.ReLU(inplace= True))
        layers.append(conv1)
        if batch_norm:
            layers.append(CondBatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace= True))
        layers.append(conv2)

        self.features = nn.Sequential( *layers )
        '''
        self.nonlinearF = nn.ReLU(inplace= True)
        if batch_norm:
            self.cbn1 = CondBatchNorm2d(in_channels, num_cls)
            self.cbn2 = CondBatchNorm2d(out_channels, num_cls)
        
    def forward(self, x, labels):
        if self.shortcut == None:
            out = self.nonlinearF(x)
            out = self.conv1(out)
            out = self.nonlinearF(out)
            out = self.conv2(out)
            return out + x
        else:
            if self.batch_norm:
                out = self.cbn1(x, labels)
                out = self.nonlinearF(out)
                out = self.conv1(out)
                out = self.cbn2(out, labels)
                out = self.nonlinearF(out)
                out = self.conv2(out)
                return out + self.shortcut(x)
            else:
                out = self.nonlinearF(x)
                out = self.conv1(out)
                out = self.nonlinearF(out)
                out = self.conv2(out)
                return out + self.shortcut(x)
    
    
    # If you use batch norm, that means you don't need to use bias parameters in convolution layers
    def _make_conv_layer(self, in_channels, out_channels, kernel_size, stride, padding, batch_norm, spec_norm, resample):
        
        if resample == 'up':
            
            conv1 = nn.Sequential(
                                    nn.UpsamplingNearest2d(scale_factor= 2),
                                    nn.Conv2d(in_channels, out_channels, 1, stride, 0),
                                            
                                    )
            conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)
            
                
            kernel_size, padding, bias = 1, 0, True
            shortcut = nn.Sequential(
                                        nn.UpsamplingNearest2d(scale_factor= 2),
                                        nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias= bias),
                                                
                                        )
                
                
        elif resample == 'down':

            if spec_norm:
                
                conv1 = spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
                conv2 = nn.Sequential( 
                                        spectral_norm(nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)),
                                        nn.AvgPool2d((2, 2))
                                        
                                        )
                
                kernel_size, padding, bias = 1, 0, True
                shortcut = nn.Sequential( 
                                            spectral_norm(nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias= bias)),
                                            nn.AvgPool2d((2, 2))
                                            
                                            )
                
                
            else:
                
                conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias= not batch_norm)
                conv2 = nn.Sequential( 
                                        nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding),
                                        nn.AvgPool2d((2, 2))
                                        
                                        )
                
                kernel_size, padding, bias = 1, 0, True
                shortcut = nn.Sequential( 
                                            nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias= bias),
                                            nn.AvgPool2d((2, 2))
                                            
                                            )   
            
                
        elif resample == None:
            
            if spec_norm:
                
                conv1 = spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
                conv2 = spectral_norm(nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding))
                shortcut = spectral_norm(nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias= True))
                
            
            else:
            
                conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
                conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)
                shortcut = nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias= True)
            
        return conv1, conv2, shortcut
    




class CriticFirstBlock(nn.Module):
    
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, spec_norm= True):
        super(CriticFirstBlock, self).__init__()

        layers = []
        
        self.conv1, self.conv2, self.shortcut = self._make_conv_layer(in_channels, out_channels, kernel_size, stride, padding, spec_norm)

        self.conv1.apply(init_weights)
        self.conv2.apply(init_weights)
        self.shortcut.apply(init_weights)

        layers.append(self.conv1)
        layers.append(nn.ReLU(inplace= True))
        layers.append(self.conv2)


        self.features = nn.Sequential(*layers)



    def forward(self, x):
        return self.features(x) + self.shortcut(x)
        
        
    def _make_conv_layer(self, in_channels, out_channels, kernel_size, stride, padding, spec_norm):
        
        
        if spec_norm:
            
            conv1 = spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding))
            conv2 = nn.Sequential( 
                                    spectral_norm(nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding)),
                                    nn.AvgPool2d((2, 2))
                                                    
                                    )
            kernel_size, padding = 1, 0
            shortcut = nn.Sequential(
                                    nn.AvgPool2d((2, 2)),
                                    spectral_norm(nn.Conv2d(in_channels, out_channels, 1, stride, 0))

                                    )
            
        else:
            
            conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
            conv2 = nn.Sequential( 
                                    nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding),
                                    nn.AvgPool2d((2, 2))
                                                    
                                    )
            kernel_size, padding = 1, 0
            shortcut = nn.Sequential(
                                    nn.AvgPool2d((2, 2)),
                                    nn.Conv2d(in_channels, out_channels, 1, stride, 0)
                                                    
                                    )   

        return conv1, conv2, shortcut


class Generator(nn.Module):
    #changed num_residual for 32by32 img size
    def __init__(self, latent_vector_dim, base_dim, num_residual= 3):
        super(Generator, self).__init__()
        
        self.num_residual = num_residual
        
        # First convolution layer for sampled latent vector z 
        self.conv_first = nn.Linear(in_features= latent_vector_dim, out_features= base_dim *(2**(num_residual)) * 4 * 4,)

        torch.nn.init.xavier_uniform_(self.conv_first.weight)
        # Make residual blocks
        for i in range(self.num_residual):
            self.add_module('residual_0' + str(i + 1), ResidualBlock(
                                                                    in_channels= base_dim*(2**(num_residual-i)),
                                                                    out_channels= base_dim*(2**(num_residual-i-1)),
                                                                    kernel_size= 3,
                                                                    stride= 1,
                                                                    padding= 1,
                                                                    resample= 'up'
                                                                    
                                                                    ))

        # Make high resolution imgs
        # Upsampling
        # Batchnorm On/Off Switch will be needed


        self.output_hr = nn.Sequential(
                            
                            #nn.InstanceNorm2d(base_dim, affine=False, momentum=1.0),
                            nn.ReLU(inplace= True),                                                     
                            nn.Conv2d(    in_channels= base_dim, out_channels= 3,
                                          kernel_size= 3, stride= 1, padding= 1),
                            nn.Tanh(),
                            
                            )
        self.output_hr.apply(init_weights)

        
        
        
    
    def forward(self, x, labels):
        
        out_gen = self.conv_first(x).reshape(x.size(0), -1, 4, 4)
        
        for i in range(self.num_residual):
            layer_name = 'residual_0' + str(i + 1)
            
            for name, module in self.named_children():
                if layer_name == name:
                    out_gen = module(out_gen, labels)

        out_hr = self.output_hr(out_gen)
        
        return out_hr
        
    

class Critic(nn.Module):
    #rum_residual changed from 4->3 for 32by32 image size
    
    def __init__(self, base_dim, num_cls= num_cls, num_residual= 3):
        super(Critic, self).__init__()
        
        self.num_residual = num_residual
        
        
        # First residual block

        self.conv_first = CriticFirstBlock(
                                                in_channels= 3,
                                                out_channels= base_dim,
                                                kernel_size= 3,
                                                stride= 1,
                                                padding= 1,
                                                spec_norm= True,
                                                )

        
        # Make residual block
        for i in range(self.num_residual):
            #get rid of i==3:
            if i == 0 or i == 1:
                resample = 'down'
            else:
                resample = None
            
            self.add_module('residual_0' + str(i + 1), 
                                                    ResidualBlock(
                                                                    in_channels= base_dim*(2**i),
                                                                    out_channels= base_dim*(2**(i+1)),
                                                                    kernel_size= 3,
                                                                    stride= 1,
                                                                    padding= 1,
                                                                    batch_norm= False,
                                                                    spec_norm= True,
                                                                    resample= resample,
                                                                    ))                                  
            
                                                                                                        
                                                                                                        

            self.fc = spectral_norm(nn.Linear(base_dim*2**num_residual, 1))
            torch.nn.init.xavier_uniform_(self.fc.weight)
            self.fc_labels = spectral_norm(nn.Linear(num_cls, base_dim*2**num_residual, bias=False))
            torch.nn.init.xavier_uniform_(self.fc_labels.weight)
            
            
        
    
    def forward(self, x, labels):
        
        out_critic = self.conv_first(x)
        
        for i in range(self.num_residual):
            layer_name = 'residual_0' + str(i + 1)

            for name, module in self.named_children():
                if layer_name == name:
                    out_critic = module(out_critic, labels)
                                                                                                        # input [NCHW] = [N x BASE_DIM x 8 x 8],
        out_features = torch.sum(F.relu(out_critic, inplace= True), dim= (2, 3))                                 # output[NCHW] = [N x BASE_DIM],
        
        out = self.fc(out_features)                                                                              # input [NCHW] = [N x BASE_DIM],
                                                                                                        # output[NCHW] = [N x NUM_CLASS],
        out_labels = self.fc_labels(labels)
        out_labels = out_labels * out_features
        out_labels = torch.sum(out_labels, dim=1)

        return out.squeeze() + out_labels.squeeze()
    
    
