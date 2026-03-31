from helpers.build_command import build_command_jai
from helpers.build_command import build_command_jai_decompress
import subprocess
import os
import cv2

# searches an optimal quality parameter (inverse compression rate) for given settings
def get_optimal_quality_param(input_path, output_path, **kwargs):
    highest_quality_possible = 50
    lowest_quality_possible = 1
    target_size = 1024

    # binary search for the optimal quality parameter.
    # If smallest and highest are consecutive numbers stop, else you run into a loop
    while highest_quality_possible >= lowest_quality_possible and highest_quality_possible - lowest_quality_possible > 1:
        current_quality = int((highest_quality_possible + lowest_quality_possible) // 2)

        command = build_command_jai(input_path, output_path, target_bpp=current_quality, **kwargs)
        print(command)
        subprocess.run(command, shell=True, executable="/bin/bash")

        modified_image_size = os.path.getsize(output_path)

        if modified_image_size <= target_size:
            lowest_quality_possible = current_quality
        else:
            current_quality = current_quality - 1
            highest_quality_possible = current_quality

    return lowest_quality_possible

def compress_to_j2k(input_path, output_path, output_path_png, **kwargs):
    # determine optimized compression ratio for a specific target size
    optimal_quality = get_optimal_quality_param(input_path, output_path, **kwargs)

    command = build_command_jai(input_path, output_path, target_bpp=optimal_quality, **kwargs)
    print("Final Settings: " + command)
    subprocess.run(command, shell=True, executable="/bin/bash")

    command = build_command_jai_decompress(output_path, output_path_png)
    subprocess.run(command, shell=True, executable="/bin/bash")

    return

# Evaluate the settings for a dataset of the following structure:
# - dataset_folder
# | - folder_per_subject
# | | - images
def evaluate_dataset(input_dir, output_dir, **kwargs):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for subfolder in os.listdir(input_dir):
        subfolder_path = os.path.join(input_dir, subfolder)
        output_subfolder_path = os.path.join(output_dir, subfolder)

        if not os.path.exists(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        for filename in os.listdir(subfolder_path):
            image_path = os.path.join(subfolder_path, filename)

            resized_input_image_path = os.path.join(output_subfolder_path, filename)[:-4] + "_161.png"
            compressed_image_path = os.path.join(output_subfolder_path, filename)[:-4] + ".bit"
            decompressed_image_path_png = os.path.join(output_subfolder_path, filename)[:-4] + "_compressed.png"

            # JPEG AI currently requires a resolution of more than 160x160 pixels
            image = cv2.imread(image_path)
            height, width = image.shape[:2]
            if height < 161 or width < 161:
                image_resized = cv2.resize(image, (161, 161))
                cv2.imwrite(resized_input_image_path, image_resized)
                image_path = resized_input_image_path

            compress_to_j2k(image_path, compressed_image_path, decompressed_image_path_png, **kwargs)