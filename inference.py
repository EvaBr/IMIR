import numpy as np
import pandas as pd
from imir import Dataset, apply_model_tiled, model_runner, mae_loss, mi_intensity
import torch
import skimage
import skimage.io as skio
import torchvision.transforms as transforms
from pathlib import Path
from tqdm import tqdm 
import networks
import re


def parser():
    import argparse
    parser = argparse.ArgumentParser(description='Generate IMIRs with an existing model.')
    parser.add_argument('--dataA', type=str, required=True, help='Folder for the test images, modality A/1.')
    parser.add_argument('--dataB', type=str, required=True, help='Folder for the test images, modality B/2.')
    parser.add_argument('--saveto', type=str, required=False, default=None, help='Folder to save the IMIRs. If not specified, the IMIRs will be saved in folder IMIRS within the given data folders.')
    parser.add_argument('--model', type=str, required=True, help='Path to the model to test.')
    parser.add_argument('--nosaving', action='store_true', help='If set, does not save the IMIRs as png files.')
    parser.add_argument('--glob', type=str, default="*", help='Glob pattern to match image files in the data folders. Default: match all.')
    args = parser.parse_args()
    return args

def main(dataA, dataB, model, saveto=None, nosaving=True, glob="*"):
    if saveto is None:
        saveto1 = Path(dataA, "imirs")
        saveto2 = Path(dataB, "imirs")
    else: 
        saveto1 = Path(saveto, "A")
        saveto2 = Path(saveto, "B")

    if not nosaving:
        saveto1.mkdir(parents=True, exist_ok=True)
        saveto2.mkdir(parents=True, exist_ok=True)

    test_transform = transforms.Compose(
        [transforms.ToTensor(),
         ],
        )
    #testset = Dataset(path1 = args.data + '/A/test', path2 = args.data + '/B/test', glob="*", transform=test_transform)
    testset = Dataset(path1 = [dataA], path2 = [dataB], glob=glob, transform=test_transform)

    print(f"Running inference with models in {model}")
    path_to_model1 = Path(model, "models", "model1_final.pth") #final.pth")
    path_to_model2 = Path(model, "models", "model2_final.pth")
    if not path_to_model1.exists() or not path_to_model2.exists():
        raise FileNotFoundError(f"Model files do not exist!")
    
    #get arch and num layers from the arguments file in the same model folder
    arch = 'gresnet'
    layers = 10
    with open(Path(model, "args.txt"), 'r') as f:
        args_content = f.read()
        match = re.search(r"arch='(.+)', name=", args_content)
        if match:
            arch = match.group(1)
        match = re.search(r'layers=(.+), arch=', args_content)
        if match:
            layers = int(match.group(1))


    if arch == 'gresnet':
        arch = networks.GConvResNetEncoder
    elif arch == 'resnet':
        arch = networks.ResNetEncoder
    else:
        assert(False)
        
    n_channels1, n_channels2 = testset.get_channel_num() 
    enc1 = arch(n_channels1, 128, 1, n_layers=layers)
    enc2 = arch(n_channels2, 128, 1, n_layers=layers)

    enc1.load_state_dict(torch.load(path_to_model1, weights_only=True))
    enc2.load_state_dict(torch.load(path_to_model2, weights_only=True))
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    enc1.to(device)
    enc2.to(device)
    enc1.eval()
    enc2.eval()
    
    with torch.no_grad():
        val_metrics = torch.zeros((len(testset),4)) # imgpair x [mae, corr, mi, input_mi]
        print("TESTING")

        names = [testset.get_name(k) for k in range(len(testset))]
        val_tqdm = tqdm(range(len(testset)), desc="Test:", bar_format='{l_bar}{bar:25} | {n_fmt}/{total_fmt} [{remaining}, {rate_fmt}] {postfix}', leave=False)
        for k in val_tqdm:
            test_im = testset[k]
            test_im = test_im.unsqueeze(0).to(device)  # add batch dimension

            test_im1 = test_im[:, :n_channels1, :, :]
            test_im2 = test_im[:, n_channels1:n_channels1+n_channels2, :, :]
            
            _,L1 = enc1(test_im1)  #apply_model_tiled(test_im1, model_runner(enc1), 512, 1)
            _,L2 = enc2(test_im2)  #apply_model_tiled(test_im2, model_runner(enc2), 512, 1)

            test_err = mae_loss(L1, L2, reduce=True).item()
            test_corr = torch.corrcoef(torch.stack([L1.flatten(), L2.flatten()]))[0,1].item()
            #print(test_corr)
            test_mi = mi_intensity(L1, L2, bins=32, normalize=False, reduce=True).item()
            test_input_mi = mi_intensity(test_im1, test_im2, bins=32, normalize=False, reduce=True).item()
        
            L1 = np.transpose(L1[0, :, ...].detach().cpu().numpy(), (1, 2, 0))
            L2 = np.transpose(L2[0, :, ...].detach().cpu().numpy(), (1, 2, 0))

            #remove when inference in separate file!
            #skio.imsave(f'./{args.test_model}/images_test/{testset.get_name(k)}_L1.png', skimage.img_as_ubyte(np.squeeze(L1)), check_contrast=False)
            #skio.imsave(f'./{args.test_model}/images_test/{testset.get_name(k)}_L2.png', skimage.img_as_ubyte(np.squeeze(L2)), check_contrast=False)
            if not nosaving:
                skio.imsave(Path(saveto1, f'{testset.get_name(k)}_L1.png'), skimage.img_as_ubyte(np.squeeze(L1)), check_contrast=False)
                skio.imsave(Path(saveto2, f'{testset.get_name(k)}_L2.png'), skimage.img_as_ubyte(np.squeeze(L2)), check_contrast=False)

            val_metrics[k,:] = torch.tensor([test_err, test_corr, test_mi, test_input_mi]) 
            val_tqdm.set_postfix({"mae": f"{test_err:.2f}", "corr": f"{test_corr:.2f}", "mi": f"{test_mi:.2f}", "input_mi": f"{test_input_mi:.2f}"})        
            
            del test_im
            del test_im1
            del test_im2
            del L1
            del L2

        val_metrics_avg = val_metrics.mean(dim=0)
        print(f"MAE: {val_metrics_avg[0]:.2f}, CORR: {val_metrics_avg[1]:.2f}, MI: {val_metrics_avg[2]:.2f}, Input MI: {val_metrics_avg[3]:.2f}")
    
    final_df = pd.DataFrame(val_metrics.numpy(), columns=["mae", "corr", "final_valMI", "input_mi"], index=names)
    if not nosaving:
        final_df.to_csv(Path(saveto1.parent, "inference_results.csv"))
        final_df.to_csv(Path(saveto2.parent, "inference_results.csv")) #in case when the two modalities have same parent, it'll just overwrite itself once, who cares. 
    return final_df

if __name__ == '__main__':
    arg = parser()
    df = main(arg.dataA, arg.dataB, arg.model, arg.saveto, arg.nosaving, arg.glob)
    #print(df)
    #df.to_csv("inference_results.csv", index=False)




