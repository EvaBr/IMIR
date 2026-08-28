# -*- coding: utf-8 -*-
# evaluate registration error and write into csv
#%%
import pandas as pd
import skimage.transform as skt
from tqdm import tqdm
import os, cv2, argparse
import numpy as np
from glob import glob
# self-defined functions
from sift import register_sift
import sys
sys.path.append(os.path.abspath("./alpha_amd"))
import alpha_amd.aamd as aamd
from pathlib import Path

# %%
def dist_coords(coords1, coords2):
    ''' Calculate the point-to-point distances between two coordinates, return a list.
    '''
    return [sum((coords1[i] - coords2[i]) ** 2) ** 0.5 for i in range(len(coords1))]

def tform_centred_rec(radian, translation, center):
    tform1 = skt.SimilarityTransform(translation=translation)
    tform2 = skt.SimilarityTransform(translation=center)
    tform3 = skt.SimilarityTransform(rotation=radian)
    tform4 = skt.SimilarityTransform(translation=-center)
    tform = tform4 + tform3 + tform2 + tform1
    return tform

# %%
def evaluate_methods(data_root, info_test_path, mode='b2a', method='SIFT'):
    '''
    data_root: 
        should contains "{data_root}/A" and "{data_root}/B" with imirs/images
        of A and B modality. 
        Corresponding images should have the same name.
    info_test_path:
        path to the info_test.csv file, if None, will search in data_root.
    '''
#    data_root='./Datasets/Balvan_patches/fold1/patch_tlevel3/'
#    mode='b2a'

    #hardcoded presets
     #za Zurich in Histo
    # dataset-specific variables
    n_aAMD_iters = 0.3
    if 'Eliceiri' in str(data_root):
        n_aAMD_iters = 1
        w=834
    else: #Balvan and Zurich
        w=300 #patch width

    coords_ref = np.array(([0,0], [0,w], [w,w], [w,0]))
    centre_patch = np.array((w, w)) / 2. - 0.5

    dir_A = str(Path(data_root) / 'A/')
    dir_B = str(Path(data_root) / 'B/')

    assert mode in ['a2b', 'b2a'], "mode must be in ['a2b', 'b2a']"
    if mode=='a2b':
        dir_src = dir_A
        dir_tar = dir_B
        L1 = 'L1'
        L2 = 'L2'
    elif mode=='b2a':
        dir_src = dir_B
        dir_tar = dir_A
        L1 = 'L2'
        L2 = 'L1'
    #print(f"dir_src: {dir_src}, dir_tar: {dir_tar}")

    suffix_src = '_' + '_'.join(os.listdir(dir_src)[0].split('_')[-2:]) #_L1_R
    name_srcs = set([name[:-len(suffix_src)] for name in os.listdir(dir_src)])
   # print("name_src", name_srcs)
    suffix_tar = '_' + '_'.join(os.listdir(dir_tar)[0].split('_')[-2:])
    name_tars = set([name[:-len(suffix_tar)] for name in os.listdir(dir_tar)])
   # print("name_tars", name_tars)
    # find common names
    f_names = name_srcs & name_tars
    f_names = list(f_names)
    f_names.sort()
  #  print("f_names", f_names)

    if info_test_path is not None:
        df = pd.read_csv(info_test_path / 'info_test.csv', index_col='Filename')
    else:
        df = pd.read_csv(data_root / 'info_test.csv', index_col='Filename')
    
    for f_name in tqdm(f_names):   
        # extract transformed patch coordinates
        # print(f_name)
        coords_trans = df.loc[
                f_name, 
                ['X1_Trans', 'Y1_Trans', 'X2_Trans', 'Y2_Trans', 'X3_Trans', 'Y3_Trans', 'X4_Trans', 'Y4_Trans']
                ].to_numpy().reshape((4, 2))
                    
                # load image (w, h)
#                img_grey = np.asarray((img_rgb[...,0] * 0.299 + img_rgb[...,1] * 0.587 + img_rgb[...,2] * 0.114), dtype=np.uint8)
        img_src = cv2.imread(dir_src + f"/{f_name}_T_{L1}.{suffix_src.split('.')[-1]}", 0)
        img_tar = cv2.imread(dir_tar + f"/{f_name}_R_{L2}.{suffix_tar.split('.')[-1]}", 0)
        if 'Zurich' in str(data_root):   # because Zurich images are stored in BGR
            if 'B' in dir_src[-2:]:
                img_src_rgb = cv2.imread(dir_src + f"/{f_name}_T_L2.{suffix_src.split('.')[-1]}")
                img_src = np.asarray((img_src_rgb[...,0] * 0.299 + img_src_rgb[...,1] * 0.587 + img_src_rgb[...,2] * 0.114), dtype=np.uint8)
            if 'B' in dir_tar[-2:]:
                img_tar_rgb = cv2.imread(dir_tar + f"/{f_name}_R_L2.{suffix_tar.split('.')[-1]}")
                img_tar = np.asarray((img_tar_rgb[...,0] * 0.299 + img_tar_rgb[...,1] * 0.587 + img_tar_rgb[...,2] * 0.114), dtype=np.uint8)
                        
        #crop the images to remove boundary issues
        #zurich: none needed really for whatever reason
        if True: #'Balvan' in data_root:
            #should cut away nr of layers basically! adapt! TODO
            img_src = img_src[15:-15, 15:-15]
            img_tar = img_tar[15:-15, 15:-15]
            # let's try with MI


        if 'aAMD' in method:
            if img_src.ndim == 2:
                img_src = np.expand_dims(img_src, axis=-1)
            if img_tar.ndim == 2:
                img_tar = np.expand_dims(img_tar, axis=-1)
            # register
            try:
                img_rec, t = aamd.register_aamd(ref_im=img_tar, flo_im=img_src, iterations=n_aAMD_iters)
                #print("WORKED")
            except:
                print(f_name)
                continue
            coords_rec = aamd.transform_coords(t, coords_in=coords_trans, centre_patch=centre_patch)
            
        elif 'SIFT' in method:
            #import matplotlib.pyplot as plt
            try:   
                img_match, img_rec, tform = register_sift(img_src, img_tar)
                #figi = plt.imshow(img_match)
                #plt.show()
                #plt.savefig(f'{data_root}/SIFT_{mode}_{f_name}.png')
                #plt.close(figi)
            except Exception as e:
                print(f_name)
                #print(e)
                continue
            coords_rec = skt.matrix_transform(coords_trans, tform.params)
        
        # calculate error
        disp_error = dist_coords(coords_rec, coords_ref)
        
        result = {
            'X1_Recover': coords_rec[0][0], 'Y1_Recover': coords_rec[0][1], 
            'X2_Recover': coords_rec[1][0], 'Y2_Recover': coords_rec[1][1], 
            'X3_Recover': coords_rec[2][0], 'Y3_Recover': coords_rec[2][1], 
            'X4_Recover': coords_rec[3][0], 'Y4_Recover': coords_rec[3][1], 
            'Error': np.mean(disp_error)}
        # update result
        df.loc[f_name, 
               ['X1_Recover', 'Y1_Recover', 'X2_Recover', 'Y2_Recover', 
                'X3_Recover', 'Y3_Recover', 'X4_Recover', 'Y4_Recover', 
                'Error']
               ] = result

    df.to_csv(data_root / f"{method}_{mode}.csv")
    return

# %% Print out success rate
# 
def success_rate(datapath, method='SIFT', patch_size=300):
    """This function gathers the results form all patch_tlevels and computes
    the success rate and average error over all patches.
    Success is defined as error less than 2% of patch size.

    datapath: main path to the results folder. Should contain folders for all 4tlevels."""

    # read results
    suc_rates=[]
    outstring = ''
    for mode in ['a2b', 'b2a']:
        dfs = [pd.read_csv(csv_path) for csv_path 
            in sorted(glob(f'{datapath}/*/{method}_{mode}.csv'))]

        suc_rates.append([df["Error"][df["Error"]<=0.02*patch_size].count()/len(df) for df in dfs])
        #sr = dfs[0]["Error"][dfs[0]["Error"]<=0.02*patch_size]
        #print(sr, sr.count(), len(dfs[0]))
        whole_df = pd.concat(dfs)
        n_success = whole_df['Error'][whole_df['Error'] <= patch_size*0.02].count()
        rate_success = n_success / len(whole_df)

        outstring += f"\n{mode}:  rate {rate_success:.3f}, avgEr {whole_df['Error'].mean():.3f}"
    outstring += '\n'
    with open(f'{datapath}/{method}_success_rate.txt', 'w') as f:
        f.write(outstring)
    print(f"Success rates for {datapath}, method {method}:")
    print(outstring)
    return suc_rates

# =============================================================================
#%%

if __name__ == '__main__':
    # for running from terminal
    parser = argparse.ArgumentParser(description='Evaluate methods.')
    parser.add_argument(
            '--data_dir', '-d', 
            help="data_dir", required=True)
    parser.add_argument(
            '--info_dir', '-i', 
            help="info_dir", required=False, default=None)
    args = parser.parse_args()


    for method in ['SIFT', 'aAMD']:
        for tlev in [1,2,3,4]:
            for mode in ['a2b', 'b2a']:
                info_test_path = None
                if args.info_dir is not None:
                    info_test_path = Path(args.info_dir) / f"patch_tlevel{tlev}"
                evaluate_methods(
                    data_root=Path(args.data_dir, f"imir_tlevel{tlev}"),
                    info_test_path=info_test_path,
                    mode=mode, method=method)

        sucRates = success_rate(args.data_dir, method=method, patch_size=834 if 'Eliceiri' in args.data_dir else 300)
        with open(args.data_dir + f'/success_by_tlevel_{method}.txt', 'w') as f:
            for sr in sucRates:
                f.write(f"{sr}\n")
