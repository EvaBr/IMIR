
import random
from typing import List, Union
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import skimage
import skimage.io as skio
from sklearn.cluster import MiniBatchKMeans
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import re
import os
import time
from tqdm import tqdm
from plot_training_curves import plot_training_curves

import networks

class Rot90Transform:
    def __init__(self, rotations=[0, 1, 2, 3], dim=[-2, -1]):
        self.rotations=rotations
        self.dim = dim
        
    def __call__(self, x):
        return torch.rot90(x, np.random.choice(self.rotations), dims=self.dim)

def list_files(path: Union[str, List[str]], glob: str) -> List[Path]:
   # print("path is ", path)
    if isinstance(path, list):
        files = []
        for i in path:
            files.extend(list(Path(i).glob(glob)))
    else:
        files = list(Path(path).glob(glob))
    return files

def match_names(files1, files2):
    filenames1 = ["_".join(f.name.split("_")[:-1]) for f in files1] #take away the last _ part (e.g., _R.png or _L1.tif)
    filenames2 = ["_".join(f.name.split("_")[:-1]) for f in files2]
   
    common_filenames = set(filenames1) & set(filenames2)
    if ((len(common_filenames)!=len(filenames1)) or (len(common_filenames)!=len(filenames2))):
        files1 = [files1[i] for i in range(len(files1)) if filenames1[i] in common_filenames]
        files2 = [files2[i] for i in range(len(files2)) if filenames2[i] in common_filenames]
    return files1, files2
    
            

class Dataset:
    def __init__(self, path1: Union[str, List[str]], path2: Union[str, List[str]], transform, glob: str="*", howmany: int=None):
        self.transform = transform
        
        files1 = list_files(path1, glob) #Path objects
        files2 = list_files(path2, glob)

        print("files1, glob1", path1, glob)
        print("files2, glob2", path2, glob)

        self.files1, self.files2 = match_names(files1, files2) #keep only matched pairs, still Path objects
        print(f"Found {len(self.files1)} pairs of images (out of {len(files1)} and {len(files2)}).")

        self.files1.sort(key=lambda x: "_".join(x.name.split("_")[:-1]))
        self.files2.sort(key=lambda x: "_".join(x.name.split("_")[:-1]))
        #with open("check.txt", "w") as fifif:
        #    fifif.write("\n".join(str((x.name, y.name)) for x, y in zip(self.files1, self.files2)))
        if howmany is not None: #assume sorting works so they're paired. 
            #self.files1 = self.files1[:howmany]
            #self.files2 = self.files2[:howmany]
            random_indices = random.sample(range(len(self.files1)), howmany)
            self.files1 = [self.files1[i] for i in random_indices]
            self.files2 = [self.files2[i] for i in random_indices]
            print(f"Using only {howmany} randomly chosen pairs of images.")
            
        
    def __len__(self):
        return len(self.files1)

    def __getitem__(self, idx):
        idx = idx % len(self.files1)

        im1 = skio.imread(self.files1[idx]).astype('float32') / 255.0
        im2 = skio.imread(self.files2[idx]).astype('float32') / 255.0
        if im1.ndim == 2:
            im1 = im1.reshape(im1.shape + (1,))
        if im2.ndim == 2:
            im2 = im2.reshape(im2.shape + (1,))
        im = np.concatenate([im1, im2], axis=-1)

        return self.transform(im)
    
    def get_name(self, idx):
        return self.files1[idx].stem
        
    
    def get_channel_num(self):
        im1 = skio.imread(self.files1[0])
        im2 = skio.imread(self.files2[0])
        
        if im1.ndim==2:
            ch_cnt1 = 1
        else:
            ch_cnt1 = im1.shape[-1]
        if im2.ndim==2:
            ch_cnt2 = 1
        else:
            ch_cnt2 = im2.shape[-1]
        
        return ch_cnt1, ch_cnt2
    

def trim_image(x, marg):
    if marg == 0:
        return x
    return x[:, :, marg:-marg, marg:-marg]

def discretize_image_with_prob(x, bins):
    x = torch.clip(x, 0.0, 1.0-1e-7) * (bins-1)
    ps = []
    for i in range(bins):
        alpha = 1.0 - torch.clip(torch.abs(x - float(i)), 0.0, 1.0)
        ps.append(alpha)
    p = torch.cat(ps, dim=1)
    return p

   
def crop_to_match(x, ref):
    if x.shape[-2] > ref.shape[-2]:
        c = (x.shape[-2]-ref.shape[-2])//2
        x = x[..., c:-c, :]
    if x.shape[-1] > ref.shape[-1]:
        c = (x.shape[-1]-ref.shape[-1])//2
        x = x[..., :, c:-c]
    return x

def exp_target(bins, sigma, lower_bound=1e-3):
    t = np.clip(np.exp(-sigma*np.arange(bins)/bins), lower_bound, None)
    return torch.tensor(t/t.sum())

def beta_target(bins, a=0.5, b=0.5, lower_bound=1e-3):
    from scipy.stats import beta
    x = (np.arange(bins+1)/(bins+1))[1:]
    t = np.clip(beta.pdf(x, a, b), lower_bound, None)
    return torch.tensor(t/t.sum())

def entropy(x, keepdim=False, maximize=False, dim=-3):
    p = torch.clip(x, 1e-7, 1.0)
    e = -x*torch.log2(p)
    result = torch.sum(e, dim=dim, keepdim=keepdim)
    if maximize:
        max_ent = compute_max_entropy(x.shape[dim])
        return max_ent - result
    else:
        return result

def compute_max_entropy(n):
    max_p = 1/n
    max_ent = -n*max_p*np.log2(max_p)
    return max_ent

def joint_entropy(x1, x2):
    for i in range(x1.shape[1]):
        x1_i = x1[..., i:i+1, :, :]
        
        joint_p = x1_i * x2
        joint_p = torch.mean(joint_p, dim=(-2, -1))
        e = entropy(joint_p, keepdim=True, dim=1)
        if i == 0:
            result = e
        else:
            result += e
    return result

def batch_joint_entropy(x1, x2):
    for i in range(x1.shape[1]):
        x1_i = x1[:, i:i+1, :, :]
        
        joint_p = x1_i * x2
        joint_p = torch.mean(joint_p, dim=(-2, -1)).mean(dim=0, keepdim=True)
        e = entropy(joint_p, keepdim=True, dim=1)
        if i == 0:
            result = e
        else:
            result += e
    return result

def batch_mi(x, y, normalize=False, reduce=True):
    p_marg1 = torch.mean(x, dim=(-2, -1)).mean(dim=0, keepdim=True)
    p_marg2 = torch.mean(y, dim=(-2, -1)).mean(dim=0, keepdim=True)
    
    h_a = entropy(p_marg1, dim=1)
    h_b = entropy(p_marg2, dim=1)
    h_ab = batch_joint_entropy(x, y)
    if normalize:
        result = (h_a + h_b - h_ab)/ (torch.clip(h_ab, 1e-2, None))
    else:
        result = (h_a + h_b - h_ab)
    if reduce:
        result = result.mean()
    return result



def mi_intensity(x1, x2, bins=32, normalize=False, reduce=True):
    if x1.shape[-3] > 1:
        x1 = x1.mean(dim=-3, keepdim=True)
    if x2.shape[-3] > 1:
        x2 = x2.mean(dim=-3, keepdim=True)
    px1 = discretize_image_with_prob(x1, bins)
    px2 = discretize_image_with_prob(x2, bins)
    
    return mi2(px1, px2, normalize=normalize, reduce=reduce)

def emd(x, y):
    # x are [bins]
    bins = x.shape[0]
    emd_sum = 0.0
    emd_cum = 0.0
    d = 1.0/bins
    for i in range(1, bins+1):
        emd_cum = x[i-1] + emd_cum - y[i-1]
        emd_sum = emd_sum + torch.abs(emd_cum)
        
    return emd_sum * d

def div_loss_kl(px, target):
    px = px.mean(dim=(0, -2, -1))
    
    return (px*torch.log2(torch.clip(px, 1e-7, None)/target)).mean()
    
def div_loss_emd(px, target):
    px = px.mean(dim=(0, -2, -1))
    
    return torch.square(emd(px, target))

def compute_pairwise_loss(Ls, similarity_fn, tau=1.0, device=None):
    """Computation of the final loss.
    
    Args:
        Ls (list): the latent spaces.
        similarity_fn (func): the similarity function between two datapoints x and y.
        tau (float): the temperature to apply to the similarities.
        device (str): the torch device to store the data and perform the computations.
    
    Returns (list of float):
        softmaxes: the loss for each positive sample (length=2N, with N=batch size).
        similarities: the similarity matrix with all pairwise similarities (2N, 2N)

    Note:
        This implementation works in the case where only 2 modalities are of
        interest (M=2). Please refer to the paper for the full algorithm.
    """
    # Computation of the similarity matrix
    # The matrix contains the pairwise similarities between each sample of the full batch
    # and each modalities.
    points = torch.cat([L.to(device) for L in Ls])
    N = Ls[0].shape[0]
    similarities = torch.zeros(2*N, 2*N).to(device)
    for i in range(2*N):
        for j in range(i+1):
            s = similarity_fn(points[i], points[j])/tau
            similarities[i, j] = s
            similarities[j, i] = s

    # Computation of the loss, one row after the other.
    irange = np.arange(2*N)
    softmaxes = torch.empty(2*N).to(device)
    for i in range(2*N):
        j = (i + N) % (2 * N)
        pos = similarities[i, j]
        # The negative examples are all the remaining points
        # excluding self-similarity
        neg = similarities[i][irange != i]
        softmaxes[i] = -pos + torch.logsumexp(neg, dim=0)
    return softmaxes.mean()

def mae_loss(x, y, reduce=True):
    loss = torch.abs(x-y).sum(dim=1)
    if reduce:
        return loss.mean(dim=(-2, -1))
    else:
        return loss    
    
def mi2(x, y, normalize=False, reduce=True):
    p_marg1 = torch.mean(x, dim=(-2, -1))
    p_marg2 = torch.mean(y, dim=(-2, -1))
    
    h_a = entropy(p_marg1, dim=1)
    h_b = entropy(p_marg2, dim=1)
    h_ab = joint_entropy(x, y)
    if normalize:
        result = (h_a + h_b - h_ab)/ (torch.clip(h_ab, 1e-2, None))
    else:
        result = (h_a + h_b - h_ab)
    if reduce:
        result = result.mean()
    return result

def p_loss2(x, y, p, reduce=True):
    if p == 1:
        loss = torch.abs(x-y).sum(dim=1)
    else:
        loss = (torch.abs(x-y)**p).sum(dim=1)
        #loss = ((torch.abs(x-y)**p).sum(dim=1))**(1.0/p)
    if reduce:
        return loss.mean(dim=(-2, -1))
    else:
        return loss
    
def registration_loss(sm1, sm2, x1, x2, pos_weight=1.0, neg_weight=1.0, tau=1.0):
    sim_pos = p_loss2(sm1, sm2, 2.0, reduce=True)
    sim_pos = sim_pos.mean()
    
    return pos_weight * sim_pos, None

def patch_self_similarity(x, y):
    assert(x.shape[0] > 1)
    
    # assumed that x and y have the same size
    for i in range(x.shape[0]-1):
        x_slice = torch.roll(x, shifts=1+i, dims=0)
        y_slice = torch.roll(y, shifts=1+i, dims=0)

        dx = mae_loss(x, x_slice, reduce=True)
        dy = mae_loss(y, y_slice, reduce=True)
       
        loss_i = torch.abs(dx-dy).mean()
        # find the maximum dissimilarity
        #mx = torch.maximum(dx, dy)
        #loss_i = torch.square((mx-dx) + (mx-dy)).mean()
        
        if i == 0:
            selfsim_loss = loss_i
        else:
            selfsim_loss = selfsim_loss + loss_i
    
    return selfsim_loss * (1.0 / (x.shape[0]-1))


def make_torch_grad_2d(device):
    kernel = np.zeros((2, 1, 3, 3), dtype='float32')
    kernel[0, 0, 1, 0] = -0.5
    kernel[0, 0, 1, 2] = 0.5
    kernel[1, 0, 0, 1] = -0.5
    kernel[1, 0, 2, 1] = 0.5
    tkern = torch.from_numpy(kernel)
    tkern = tkern.to(device)
    #gaussian = transforms.GaussianBlur(kernel_size=7, sigma=0.5)
    def apply_grad(B, epsilon=1e-5):
        #B = gaussian(B)
        G = torch.conv2d(B, tkern, bias=None, stride=1, padding=1)
        G_norm = torch.sqrt(torch.sum(torch.square(G), dim=1, keepdim=True) + epsilon**2)
        #G_norm = torch.clip(torch.norm(G, p=2, dim=1, keepdim=True), 1e-5, None)
        return G, G_norm
    return apply_grad

def hann_window(x, n):
    return (1.0/n) * np.cos(np.pi*(x-0.5))**2

def apply_model_tiled(input, model, n, n_channels=1):
    with torch.no_grad():
        output = torch.zeros((input.shape[0], n_channels, input.shape[2], input.shape[3]), device=input.device, dtype=torch.float32)
        weight = torch.zeros((1, 1, input.shape[2], input.shape[3]), device=input.device, dtype=torch.float32)

        # create a triangular weight-mask
        #mask = np.zeros((n, n))
        sp = np.linspace(0, 1, n, endpoint=True)
        xv, yv = np.meshgrid(sp, sp)
        mask = hann_window(xv, n) * hann_window(yv, n)#(1.0-2.0*(np.abs(0.5-xv))) * (1.0-2.0*(np.abs(0.5-yv)))
        mask = torch.clip(torch.tensor(mask.astype('float32'), device=input.device), 1e-7, None)
        for y in range(0, input.shape[-2], n//2):
            for x in range(0, input.shape[-1], n//2):
                #print(f'Processing {y} {x}')
                tile = input[:, :, y:y+n, x:x+n]
                mask_xy = mask[:tile.shape[-2], :tile.shape[-1]]
                tile_output = model(tile)
                
                output[:, :, y:y+tile.shape[-2], x:x+tile.shape[-1]] += tile_output * mask_xy
                weight[0, 0, y:y+tile.shape[-2], x:x+tile.shape[-1]] += mask_xy
                
                del tile_output
                del mask_xy
                del tile
                #print(y, x)
            
    return output / weight

def model_runner(model):
    def runit(input):
        _, L = model(input)
        return L
    return runit

  
def getparamstr(args):
    wstrs = []
    for w in [args.posw, args.klw, args.emdw, args.miw, args.gradwcm]:
        dot = str(w).split(".") + ["0"]
        w = dot[0] +  dot[1].ljust(2,"0")
        wstrs.append(w)
    param_str = "_".join(wstrs)
    return param_str


def main():
    
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(description='Learning IMIR generation with labels.')
    parser.add_argument('--datasetpath1', nargs='+', required=True, help='path(s) of the dataset modality 1')
    parser.add_argument('--datasetpath2', nargs='+', required=True, help='path(s) of the dataset modality 2')
    parser.add_argument('--valpath1', nargs='+', required=False, default=[], help='path(s) of the valid.data modality 1')
    parser.add_argument('--valpath2', nargs='+', required=False, default=[], help='path(s) of the valid.data modality 2')
    parser.add_argument('--posw', type=float, default=1.0, required=False, help='weight for the positive loss term (default 1.0)')
    parser.add_argument('--negw', type=float, default=0.0, required=False, help='weight for the negative loss term (default 1.0)')
    parser.add_argument('--miw', type=float, default=1.0, required=False, help='weight for the MI loss term (default 1.0)')
    parser.add_argument('--klw', type=float, default=1.0, required=False, help='weight for the KL loss term (default 1.0)')
    parser.add_argument('--emdw', type=float, default=1.0, required=False, help='weight for the EMD loss term (default 1.0)')
    parser.add_argument('--gradwcm', type=float, default=0.25, required=False, help='weight for the cross-modal grad loss term (default 0.25)')
    parser.add_argument('--epochs', type=int, default=50, required=False, help='number of epochs')
    parser.add_argument('--labels', type=int, default=1, required=False, help='Enable segmentation labels for training')
    parser.add_argument('--infonce', action='store_true', default=False, help='Use the infonce loss for the contrastive learning')
    parser.add_argument('--tau', type=float, default=0.5, required=False, help='Temperature for infonce (default 0.5)')
    parser.add_argument('--layers', type=int, default=10, required=False, help='The number of internal residual layers (default 10)')
    parser.add_argument('--arch', type=str, default='gresnet', required=False, help='The arch of the network [resnet, gresnet] (default resnet)')
    parser.add_argument('--name', type=str, default=None, required=False, help='name of the experiment')
    parser.add_argument('--patchsize', type=int, default=128, required=False, help='Patch size for the training (default 128)')
    parser.add_argument('--batchsize', type=int, default=8, required=False, help='Batch size for the training (default 8)')
    parser.add_argument('--exp', type=float, default=1, required=False, help="Exponent for distro")
    parser.add_argument('--distro', type=str, default='exp', required=False, help='Type of target distro [exp, beta] (default exp)')
    parser.add_argument('--bins', type=int, default=32, required=False, help='Number of bins for the discretization (default 32)')
    parser.add_argument('--howmany', type=int, default=None, required=False, help='Use only this many image pairs from the dataset (default None=all)')
    args = parser.parse_args()
    epochs = args.epochs
    ENABLE_LABELS = args.labels > 0

    # name = args.name + f"_lay{args.layers}_w{getparamstr(args)}_bs{args.batchsize}_ps{args.patchsize}_" 
    if args.name is None:
        name = f"output_lay{args.layers}_w{getparamstr(args)}_bs{args.batchsize}_ps{args.patchsize}_" 
        if args.howmany is not None:
            name += f"fewshot{args.howmany}_"
        name += datetime.now().strftime("%m%d%H")
    else:
        name = args.name
    
    datasetpath1 = args.datasetpath1
    datasetpath2 = args.datasetpath2
    valpath1 = args.valpath1
    valpath2 = args.valpath2

    crop=0
    trainglob="*_R.*"
    if 'Eliceiri' in datasetpath1 or "Eliceiri" in datasetpath1[0]:
        crop=200
        trainglob="*"
    
    batch_size = args.batchsize #BATCH_SIZE
    patch_size = args.patchsize #PATCH_SIZE

    np.set_printoptions(suppress=True)    

    #save the args to txt to remember the parameters
    os.makedirs(f'./{name}/', exist_ok=True)
    os.makedirs(f'./{name}/images', exist_ok=True)
    os.makedirs(f'./{name}/models', exist_ok=True)

    with open(f'./{name}/args.txt', 'w') as fil:
        fil.write(f"{args}\n")

    
    #transforms.Normalize((0.5), (0.5))
    transform = transforms.Compose(
        [transforms.ToTensor(),
         Rot90Transform(),
         transforms.RandomCrop(size=(patch_size, patch_size))
        ])
    
    test_transform = transforms.Compose(
        [transforms.ToTensor(),
         ],
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)

    #eg. 
    # train:
    # path1 = [data/Balvan_patches/fold1/patch_tlevel1/A/test]
    # path2 = [data/Balvan_patches/fold1/patch_tlevel1/B/test]
    # val:
    # path1 = [data/Balvan_patches/fold2/patch_tlevel1/A/test, data/Balvan_patches/fold3/patch_tlevel1/A/test]
    # path2 = [data/Balvan_patches/fold2/patch_tlevel1/B/test, data/Balvan_patches/fold3/patch_tlevel1/B/test]

    #trainset = Dataset(path1 = [i + '/train' for i in datasetpath1], path2 = [i + '/train' for i in datasetpath2], glob="*_R.*", howmany=args.howmany, transform=transform)
    #testset = Dataset(path1 = [i + '/test' for i in datasetpath1], path2 = [i + '/test' for i in datasetpath2], glob="*_R.*", transform=test_transform)
    trainset = Dataset(path1 = datasetpath1, path2 = datasetpath2, glob=trainglob, howmany=args.howmany, transform=transform)
    testset = Dataset(path1 = valpath1, path2 = valpath2, glob=trainglob, transform=test_transform)
    #print(len(testset))
    if args.howmany is not None:
        #save the list of files used for training in a text file. 
        with open(f'./{name}/train_files_list.txt', 'w') as fil:
            for f1, f2 in zip(trainset.files1, trainset.files2):
                fil.write(f"{f1} , {f2}\n")

    n_channels1, n_channels2 = trainset.get_channel_num()
    
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                          shuffle=True, num_workers=1)

    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                         shuffle=False, num_workers=1)

    n_out_channels = 1 # We only support 1 channels
    downsample = 1
    noise = 0.01
    tau=1.0
    ENABLE_BLURRING = False
    INFERENCE_ON_GPU = True
    if ENABLE_BLURRING:
        in_channels_enc1 = 2*n_channels1
        in_channels_enc2 = 2*n_channels2
    else:
        in_channels_enc1 = n_channels1
        in_channels_enc2 = n_channels2

    if args.arch == 'gresnet':
        arch = networks.GConvResNetEncoder
    elif args.arch == 'resnet':
        arch = networks.ResNetEncoder
    else:
        assert(False)
        
    enc1 = arch(in_channels_enc1, 128, n_out_channels, n_layers=args.layers)
    enc2 = arch(in_channels_enc2, 128, n_out_channels, n_layers=args.layers)

    optimizer_enc1 = optim.Adam(enc1.parameters(), lr=1e-5, weight_decay=0)
    optimizer_enc2 = optim.Adam(enc2.parameters(), lr=1e-5, weight_decay=0)
    
    grad_fun = make_torch_grad_2d(device)
    
    pos_weight = args.posw
    neg_weight = args.negw
    mi_weight = args.miw
    grad_weight_cm = args.gradwcm
    kl_weight = args.klw
    emd_weight = args.emdw
    step_index = 0
    exp = args.exp

    columns = ['pos_loss', 'kl_loss', 'emd_loss', 'intensity_loss', 'grad_loss_cm', "total_loss", "val_mae", "val_corr", "val_mi", "val_mi_input"]
    per_epoch_losses = torch.zeros((epochs, len(columns))) #TODO
    per_epoch_csv = pd.DataFrame(columns=columns)
    per_epoch_csv.to_csv(f'./{name}/losses.csv', index=False)

    best_epoch = 0
    best_val_mi = 0
    for epoch in range(epochs):
        print("EPOCH:", epoch)
        if INFERENCE_ON_GPU or epoch == 0:
            enc1.to(device)
            enc2.to(device)

        running_enc_loss = 0.0
        enc_n = 1e-7
        batch_loss_terms = torch.zeros((len(trainloader), 6)) 
        enc1.train()
        enc2.train()
        tqdm_trainloader = tqdm(trainloader, desc="Train:", bar_format='{l_bar}{bar:20} | {n_fmt}/{total_fmt} [{remaining}, {rate_fmt}] {postfix}', leave=False)
        for i, data in enumerate(tqdm_trainloader, 0):
            #print(f'loading {i}', end='', flush=True)
            RECT_VAL = -2.0
            inputs = data
            inputs = inputs.to(device)
            
            inputs1 = inputs[:, :in_channels_enc1, :, :]
            inputs2 = inputs[:, in_channels_enc1:in_channels_enc1+in_channels_enc2, :, :]
            labels = inputs[:, in_channels_enc1+in_channels_enc2:, :, :] # labels if there are any
            
            #with torch.no_grad():
            #    inputs1 = inputs1 + 0.01 * torch.randn(inputs1.shape, device=device)
            #    inputs2 = inputs2 + 0.01 * torch.randn(inputs2.shape, device=device)
                                              
            if True:
                optimizer_enc1.zero_grad()
                optimizer_enc2.zero_grad()
                                                       
                logs1, x_clust_logit1 = enc1(inputs1)
                logs2, x_clust_logit2 = enc2(inputs2)

                grad_eps = 1e-4
                g1, gm1 = grad_fun(x_clust_logit1.mean(dim=1, keepdim=True), epsilon=grad_eps)
                g2, gm2 = grad_fun(x_clust_logit2.mean(dim=1, keepdim=True), epsilon=grad_eps)
                with torch.no_grad():
                    g1_in, gm1_in = grad_fun(inputs1[:, :n_channels1, :, :].mean(dim=1, keepdim=True), epsilon=grad_eps)
                    g2_in, gm2_in = grad_fun(inputs2[:, :n_channels2, :, :].mean(dim=1, keepdim=True), epsilon=grad_eps)
                    g1_in = g1_in / gm1_in
                    g2_in = g2_in / gm2_in
                    grad_cross_modal_weight_mask = torch.square(((g1_in*g2_in)).sum(dim=1, keepdim=True))
                
                marg = 4
                logs1 = trim_image(logs1, marg)
                logs2 = trim_image(logs2, marg)
                x_clust_logit1 = trim_image(x_clust_logit1, marg)
                x_clust_logit2 = trim_image(x_clust_logit2, marg)
                
                g1_in = trim_image(g1_in, marg)
                g2_in = trim_image(g2_in, marg)
                g1 = trim_image(g1, marg)
                g2 = trim_image(g2, marg)
                gm1 = trim_image(gm1, marg)
                gm2 = trim_image(gm2, marg)
                grad_cross_modal_weight_mask = trim_image(grad_cross_modal_weight_mask, marg)
                    
                x_clust1 = x_clust_logit1
                x_clust2 = x_clust_logit2

                inputs_cropped1 = crop_to_match(inputs1, x_clust1)#inputs1[:, :, pad_n:-pad_n, pad_n:-pad_n]
                inputs_cropped2 = crop_to_match(inputs2, x_clust2)#inputs2[:, :, pad_n:-pad_n, pad_n:-pad_n]
                #labels_cropped = crop_to_match(labels, x_clust1)

                if args.infonce:
                    loss_positive = compute_pairwise_loss([x_clust_logit1, x_clust_logit2], lambda x, y: -(x - y).pow(2).mean(), args.tau, x_clust_logit1.device)
                    loss_negative = torch.zeros(1, dtype=torch.float32, device=loss_positive.device)
                else:
                    loss_positive, loss_negative = registration_loss(logs1, logs2, x_clust_logit1, x_clust_logit2, pos_weight=1.0, neg_weight=1.0, tau=tau)
                 #   loss_self_sim = patch_self_similarity(x_clust_logit1, x_clust_logit2)
                # loss_positive = ((log1-logs2)**2).sum(dim=1).mean()

                bins_int = args.bins 
                px1 = discretize_image_with_prob(x_clust1.mean(dim=1, keepdim=True), bins_int)
                px2 = discretize_image_with_prob(x_clust2.mean(dim=1, keepdim=True), bins_int)
                with torch.no_grad():
                    px_in1 = discretize_image_with_prob(inputs_cropped1.mean(dim=1, keepdim=True), bins_int)
                    px_in2 = discretize_image_with_prob(inputs_cropped2.mean(dim=1, keepdim=True), bins_int)
                intensity_loss2 = (1.0 - batch_mi(px1, px_in2, normalize=True, reduce=True))
                intensity_loss3 = (1.0 - batch_mi(px_in1, px2, normalize=True, reduce=True))

                intensity_loss = (1.0/2.0) * (intensity_loss2 + intensity_loss3)


               # target = exp_target(bins_int, exp) #1.0 orginally; exp decay. 5.0 properly exp decay, 0.0 uniform
               # print(target)
                if args.distro == 'exp':
                    target = exp_target(bins_int, exp) # exp distro
                else:
                    target = beta_target(bins_int) # beta distro
               # print(target)
                target = target.to(device)

                # diversity loss is a combination of the KL-divergence and Earth Mover's Distance between the
                # discretized distribution and the target distribution
                loss_kl = div_loss_kl(px1, target) + div_loss_kl(px2, target) 
                loss_emd = div_loss_emd(px1, target) + div_loss_emd(px2, target)
                div_loss = kl_weight*loss_kl + emd_weight*loss_emd

                cm1 = ((1.0-torch.square(((g1*g2_in/gm1)).sum(dim=1, keepdim=True)))).mean()
                cm2 = ((1.0-torch.square(((g2*g1_in/gm2)).sum(dim=1, keepdim=True)))).mean()
                grad_loss_cross_modal = cm1 + cm2
     
                loss = pos_weight * loss_positive + div_loss + mi_weight * intensity_loss + grad_weight_cm * grad_loss_cross_modal 

                loss.backward()
                            
                optimizer_enc1.step()
                optimizer_enc2.step()
                
                step_index += inputs.shape[0] # active batch size

                running_enc_loss += loss.item()
                enc_n += 1
 
                batch_loss_terms[i, :] = torch.tensor([loss_positive.item(), loss_kl.item(), loss_emd.item(), intensity_loss.item(), grad_loss_cross_modal.item(), loss.item()])
                #print("losses:", ["{0:.5f}".format(v) for v in batch_loss_terms[i,:]])
                running_losses = batch_loss_terms[:i+1, :].mean(axis=0)
                tqdm_trainloader.set_postfix({"l+": f"{running_losses[0]:.2f}", "kl": f"{running_losses[1]:.2f}", "emd": f"{running_losses[2]:.2f}", "mi": f"{running_losses[3]:.2f}", "gcm": f"{running_losses[4]:.2f}", "wL": f"{running_losses[5]:.2f}"})
                #tqdm_trainloader.set_postfix({"l+": f"{running_enc_loss/enc_n:.2f}"}, ) #{'loss': f"{running_enc_loss/enc_n:.5f}"})
        
        loss_terms = batch_loss_terms.mean(axis=0)
        per_epoch_losses[epoch, :6] = loss_terms[:]

        print(f"[{epoch}] Train Encoder Loss: {loss_terms[-1]:.3f} (l+ {loss_terms[0]:.3f}, kl {loss_terms[1]:.3f}, emd {loss_terms[2]:.3f}, mi {loss_terms[3]:.3f}, gcm {loss_terms[4]:.3f})")


        if INFERENCE_ON_GPU == False:
            enc1.to('cpu')
            enc2.to('cpu')
        enc1.eval()
        enc2.eval()
        #print("Len testset = ", len(testset))
        if len(testset) > 0:
            with torch.no_grad():
                val_metrics = torch.tensor([0.0, 0.0, 0.0, 0.0]) # [mae, corr, mi, input_mi])
                #print("TESTING")
                #if (epoch >0) and (epoch%100 == 0):
                #    torch.save(enc1.state_dict(), f'./{name}/models/model1_{epoch}.pth')
                #    torch.save(enc2.state_dict(), f'./{name}/models/model2_{epoch}.pth')

                val_tqdm = tqdm(range(len(testset)), desc="Test:", bar_format='{l_bar}{bar:10} | {n_fmt}/{total_fmt} [{remaining}, {rate_fmt}] {postfix}', leave=False)
                for k in val_tqdm:
                #  t1 = time.time()
                #  print(f'Processing image {testset.get_name(k)}')
                    test_im = testset[k]
                    test_im = test_im.unsqueeze(0)#.to(device)
                    if INFERENCE_ON_GPU:
                        test_im = test_im.to(device)

                    #WHAT IS GOING ON HERE?
                    sx = test_im.shape[-2]
                    sy = test_im.shape[-1]

                    test_im1 = test_im[:, :in_channels_enc1, crop:sx-crop, crop:sy-crop]
                    test_im2 = test_im[:, in_channels_enc1:in_channels_enc1+in_channels_enc2, crop:sx-crop, crop:sy-crop]
                    
                    #print('Processing modality 1')
                    L1 = apply_model_tiled(test_im1, model_runner(enc1), 512, 1)
                    #print('Processing modality 2')
                    L2 = apply_model_tiled(test_im2, model_runner(enc2), 512, 1)

                    #print('Computing measures')

                    test_err = mae_loss(L1, L2, reduce=True).item()
                    test_corr = torch.corrcoef(torch.stack([L1.flatten(), L2.flatten()]))[0,1].item()
                    test_mi = mi_intensity(L1, L2, bins=32, normalize=False, reduce=True).item()
                    if epoch==0:
                        # compute the input MI only once, for the first epoch
                        # this is used to compare the MI of the latent space with the input MI
                        # to see if the latent space is more informative than the input
                        # this is not used for training, just for evaluation
                        test_input_mi = mi_intensity(test_im1, test_im2, bins=32, normalize=False, reduce=True).item()
                        
                    
                
                    L1 = np.transpose(L1[0, :, ...].detach().cpu().numpy(), (1, 2, 0))
                    L2 = np.transpose(L2[0, :, ...].detach().cpu().numpy(), (1, 2, 0))
                    
                #  print("SHAPE L1,L2:", L1.shape, L2.shape)
                #  print('Saving images')

                    skio.imsave(f'./{name}/images/{testset.get_name(k)}_L1.png', skimage.img_as_ubyte(np.squeeze(L1)), check_contrast=False)
                    skio.imsave(f'./{name}/images/{testset.get_name(k)}_L2.png', skimage.img_as_ubyte(np.squeeze(L2)), check_contrast=False)

                #   t2 = time.time()
                #   print('Time elapsed: ', t2-t1)
                    val_metrics += torch.tensor([test_err, test_corr,test_mi, test_input_mi]) #currently 0 for the training loss on val set. Not sure if needed. 
                    #print(f'mae: {test_err}, MI: {test_mi}, input MI: {test_input_mi}')   
                    val_tqdm.set_postfix({"mae": f"{test_err:.2f}", "corr": f"{test_corr:.2f}", "mi": f"{test_mi:.2f}"})        
                    
                    del test_im
                    del test_im1
                    del test_im2
                    del L1
                    del L2

            per_epoch_losses[epoch, 6:] = val_metrics/len(testset)
            print(f"[{epoch}] Validation MAE: {per_epoch_losses[epoch, 6]:.3f}, Corr: {per_epoch_losses[epoch, 7]:.3f}, MI: {per_epoch_losses[epoch, 8]:.3f}, Input MI: {per_epoch_losses[0, 9]:.3f}")
            test_input_mi = per_epoch_losses[0, 9] #keep the input mi the same for all epochs, no need to recompute.

            if per_epoch_losses[epoch, 8] > best_val_mi:
                best_val_mi = per_epoch_losses[epoch, 8]
                best_epoch = epoch
                torch.save(enc1.state_dict(), f'./{name}/models/model1_best.pth')
                torch.save(enc2.state_dict(), f'./{name}/models/model2_best.pth')
                #move even saved figures to the "best" folder
                os.makedirs(f'./{name}/best_images', exist_ok=True)
                for file in os.listdir(f'./{name}/images'):
                    if file.endswith('.png'):
                        shutil.move(f'./{name}/images/{file}', f'./{name}/best_images/{file}')
                print(f"Best model saved at epoch {best_epoch} with MI {best_val_mi:.3f}")
            
        per_epoch_csv = pd.DataFrame(per_epoch_losses[:epoch+1, :], columns=columns)
        per_epoch_csv.to_csv(f'./{name}/losses.csv', index=False) #update the csv file after every epoch!
    
    #per_epoch_losses = per_epoch_losses.cpu().numpy()
    #np.save(f'./{name}/losses.npy', per_epoch_losses)
    #training completed, save final models
    torch.save(enc1.state_dict(), f'./{name}/models/model1_final.pth')
    torch.save(enc2.state_dict(), f'./{name}/models/model2_final.pth')

    plot_training_curves(Path(f"./{name}"))
            
if __name__ == '__main__':
    main()
        
        
        
        
        