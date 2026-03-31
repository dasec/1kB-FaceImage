from PIL import Image
import numpy as np
from skimage.metrics import structural_similarity as ssim
import math

# Returns the structural similarity index (SSIM) of two images
def get_ssim(image_path_1, image_path_2):
    # The images must be of the same resolution. Since face recognition needs a resolution of
    # 112x112 the same size is also chosen here
    size = (112, 112)

    # Load images and resize them accordingly
    img1 = Image.open(image_path_1).convert("RGB").resize(size, Image.BILINEAR)
    img2 = Image.open(image_path_2).convert("RGB").resize(size, Image.BILINEAR)

    # Convert the images to numpy arrays
    img1 = np.array(img1)
    img2 = np.array(img2)

    # Calculate SSIM
    score = ssim(img1, img2, channel_axis=2)

    return score

# Returns the FMR and the FNMR for two .csv files for a given threshold
def get_fmr_and_fnmr(mated_csv, non_mated_csv, threshold):
    # Load .csv files
    mated= np.loadtxt(mated_csv, delimiter=",")
    non_mated = np.loadtxt(non_mated_csv, delimiter=",")

    false_non_matches = np.sum(mated < threshold)
    false_matches = np.sum(non_mated >= threshold)

    mated_total = len(mated)
    non_mated_total = len(non_mated)

    fnm_p = false_non_matches / mated_total * 100
    fm_p = false_matches / non_mated_total * 100

    return fm_p, fnm_p

# Returns the sensitivity index for two given .csv files
def get_sensitivity_index(mated_csv, non_mated_csv):
    # Load .csv files
    mated_scores = np.loadtxt(mated_csv, delimiter=",")
    non_mated_scores = np.loadtxt(non_mated_csv, delimiter=",")

    sensitivity_index = d_prime(mated_scores, non_mated_scores)

    return sensitivity_index

# Returns the sensitivity index for two given distributions
def d_prime(distribution1, distribution2):
    mean1, mean2 = np.mean(distribution1), np.mean(distribution2)
    std1, std2 = np.std(distribution1), np.std(distribution2)
    return abs(mean1 - mean2) / math.sqrt(0.5 * (std1 ** 2 + std2 ** 2))