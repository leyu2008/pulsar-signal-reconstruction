"""Small residual models; observed samples are copied unchanged."""
import torch
from torch import nn

class Reconstructor(nn.Module):
    def __init__(self,kind='cnn',use_mask=True):
        super().__init__(); self.kind=kind; self.use_mask=use_mask
        channels=2 if use_mask else 1
        if kind=='mlp':
            self.net=nn.Sequential(nn.Flatten(),nn.Linear(channels*256,96),nn.ReLU(),
                                   nn.Linear(96,64),nn.ReLU(),nn.Linear(64,256))
        elif kind=='cnn':
            self.net=nn.Sequential(nn.Conv1d(channels,24,7,padding=3),nn.ReLU(),
                                   nn.Conv1d(24,32,7,padding=3),nn.ReLU(),
                                   nn.Conv1d(32,24,7,padding=3),nn.ReLU(),nn.Conv1d(24,1,7,padding=3))
        else:
            raise ValueError(kind)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        residual=self.net(x if self.use_mask else x[:,:1]).reshape(x.shape[0],256)
        return x[:,0]+residual*(1-x[:,1])
