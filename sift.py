# -*- coding: utf-8 -*-

import os, cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import skimage.io as skio
import skimage.transform as skt
from skimage.measure import ransac


# %% Python replacement for cv2.drawMatches()
def draw_matches(img1, kp1, img2, kp2, matches, color=None): 
    """Draws lines between matching keypoints of two images.  
    Keypoints not in a matching pair are not drawn.
    Places the images side by side in a new image and draws circles 
    around each keypoint, with line segments connecting matching pairs.
    You can tweak the r, thickness, and figsize values as needed.
    Args:
        img1: An openCV image ndarray in a grayscale or color format.
        kp1: A list of cv2.KeyPoint objects for img1.
        img2: An openCV image ndarray of the same format and with the same 
        element type as img1.
        kp2: A list of cv2.KeyPoint objects for img2.
        matches: A list of DMatch objects whose trainIdx attribute refers to 
        img1 keypoints and whose queryIdx attribute refers to img2 keypoints.
        color: The color of the circles and connecting lines drawn on the images.  
        A 3-tuple for color images, a scalar for grayscale images.  If None, these
        values are randomly generated.  
    """
    # We're drawing them side by side.  Get dimensions accordingly.
    # Handle both color and grayscale images.
#    if len(img1.shape) == 3:
#        new_shape = (max(img1.shape[0], img2.shape[0]), img1.shape[1]+img2.shape[1], img1.shape[2])
#    elif len(img1.shape) == 2:
#        new_shape = (max(img1.shape[0], img2.shape[0]), img1.shape[1]+img2.shape[1])
    if len(img1.shape) == 2:
        img1 = np.repeat(img1.reshape(img1.shape[0], img1.shape[1], 1), 3, axis=-1)
    if len(img2.shape) == 2:
        img2 = np.repeat(img2.reshape(img2.shape[0], img2.shape[1], 1), 3, axis=-1)
    
    new_shape = (max(img1.shape[0], img2.shape[0]), img1.shape[1]+img2.shape[1], 3)
    
    new_img = np.zeros(new_shape, type(img1.flat[0]))  
    # Place images onto the new image.
    new_img[0:img1.shape[0],0:img1.shape[1]] = img1
    new_img[0:img2.shape[0],img1.shape[1]:img1.shape[1]+img2.shape[1]] = img2
    
    # Draw lines between matches.  Make sure to offset kp coords in second image appropriately.
    r = 5
    thickness = 2
    if color:
        c = color
    for m in matches:
        # Generate random color for RGB/BGR and grayscale images as needed.
        if not color: 
            c = np.random.randint(0,256,3)# if len(img1.shape) == 3 else np.random.randint(0,256)
            c = (int(c[0]), int(c[1]), int(c[2]))
        # So the keypoint locs are stored as a tuple of floats.  cv2.line(), like most other things,
        # wants locs as a tuple of ints.
        end1 = tuple(np.round(kp1[m.queryIdx].pt).astype(int))
        end2 = tuple(np.round(kp2[m.trainIdx].pt).astype(int) + np.array([img1.shape[1], 0]))
        cv2.line(new_img, end1, end2, c, thickness)
        cv2.circle(new_img, end1, r, c, thickness)
        cv2.circle(new_img, end2, r, c, thickness)
    return new_img

# %%
def register_sift(img1, img2, ttype='rigid', equalhist=False):
    ''' Register img1 to img2
    '''
    img1_ori = img1

    sift = cv2.xfeatures2d.SIFT_create(500)    
    keypoints1, descriptors1 = sift.detectAndCompute(img1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2, None)

    #from skimage.feature import match_descriptors, plot_matched_features, SIFT
    #descriptor_extractor = SIFT()
    #descriptor_extractor.detect_and_extract(img1)
    #keypoints1 = descriptor_extractor.keypoints
    #descriptors1 = descriptor_extractor.descriptors
    #descriptor_extractor.detect_and_extract(img2)
    #keypoints2 = descriptor_extractor.keypoints
    #descriptors2 = descriptor_extractor.descriptors
    #matches = match_descriptors(
    #    descriptors1, descriptors2, max_ratio=0.6, cross_check=True
    #)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = bf.match(descriptors1, descriptors2)
    matches = sorted(matches, key = lambda x:x.distance)
    
    img3 = None
    #img3 = cv2.drawMatches(img1, keypoints1, img2, keypoints2, matches[:15], None, flags=2)
    #img3 = draw_matches(img1, keypoints1, img2, keypoints2, matches[:15], color=None)
    #plt.imshow(img3)
    
    #print(f"num matches: {len(matches)}")
    #print(f"num descriptors1: {len(descriptors1)}, num descriptors2: {len(descriptors2)}")
    # Extract location of good matches
    points1 = np.zeros((len(matches), 2), dtype=np.float32)
    points2 = np.zeros((len(matches), 2), dtype=np.float32)
    for i, match in enumerate(matches):
        points1[i, :] = keypoints1[match.queryIdx].pt #match[0]]
        points2[i, :] = keypoints2[match.trainIdx].pt #match[1]]

    if ttype == 'rigid':
    # if RANSAC
        tform, inliers = ransac((points2, points1), skt.EuclideanTransform, min_samples=3,
                                       residual_threshold=2, max_trials=100, rng=42)
        outliers = inliers == False
      #  print(f"num inliers: {np.sum(inliers)}, num outliers: {np.sum(outliers)}")
      #  print(img1_ori.shape)
      #  print(tform.params)
        img1Reg = skt.warp(img1_ori, tform)
    
    elif ttype == 'affine':
        h, mask = cv2.estimateAffinePartial2D(points1, points2, method=cv2.RANSAC) 
        height, width = img2.shape[:2]
        img1Reg = cv2.warpAffine(img1_ori, h, (width, height))
    
    return img3, img1Reg, tform



def register_sift_batch_eliceiri(data_root, target_dir, mode='a2b'):
#    data_root='./Datasets/Eliceiri_test/processed/'
#    target_dir = './outputs/SIFT/Eliceiri/'
#    assert mode in ['a2b', 'b2a'], "mode must be in ['a2b', 'b2a']"
#    dirA = data_root + 'A/test/'
#    dirB = data_root + 'B/test/'
    
    dir_matches = target_dir + 'matches'
    dir_results = target_dir + 'results'
    if not os.path.exists(dir_matches):
        os.makedirs(dir_matches)
    if not os.path.exists(dir_results):
        os.makedirs(dir_results)
 
    assert mode in ['a2b', 'b2a', 'a2a', 'b2b'], "mode must be in ['a2b', 'b2a', 'a2a', 'b2b']"
    if mode=='a2b':
        dir_src = data_root + 'A/test/'
        dir_tar = data_root + 'B/test/'
    elif mode=='b2a':
        dir_src = data_root + 'B/test/'
        dir_tar = data_root + 'A/test/'
    elif mode=='a2a':
        dir_src = data_root + 'A/test/'
        dir_tar = data_root + 'A/test/'
    elif mode=='b2b':
        dir_src = data_root + 'B/test/'
        dir_tar = data_root + 'B/test/'
        
    suffix_src = '_' + os.listdir(dir_src)[0].split('_')[-1]
    name_srcs = set([name[:-len(suffix_src)] for name in os.listdir(dir_src)])
    suffix_tar = '_' + os.listdir(dir_tar)[0].split('_')[-1]
    name_tars = set([name[:-len(suffix_tar)] for name in os.listdir(dir_tar)])
    f_names = name_srcs & name_tars
    f_names = list(f_names)
    f_names.sort()
    
    for f_name in tqdm(f_names):
        img_src = cv2.imread(dir_src + f'{f_name}_T.tif')
        img_tar = cv2.imread(dir_tar + f'{f_name}_R.tif')
        try:
            img_match, img_rec, tform = register_sift(img_src, img_tar)
        except:
            height_src, width_src = img_src.shape
            width_tar = img_tar.shape[1]
            img_match = np.zeros((height_src, width_src+width_tar))
            img_rec = np.zeros((height_src, width_src))
        
        skio.imsave(f'{dir_matches}/{f_name}.tif', img_match)
        skio.imsave(f'{dir_results}/{f_name}_rec.tif', img_rec)
    return

# %%
if __name__ == '__main__':

    register_sift_batch_eliceiri(
            data_root='./Data/Eliceiri/test/', 
            target_dir='./output_Eliceiri_a2b/',
            mode='a2b')
    register_sift_batch_eliceiri(
            data_root='./Data/Eliceiri/test/', 
            target_dir='./output_Eliceiri_b2a/',
            mode='b2a')


