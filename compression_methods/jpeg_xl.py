from helpers.build_command import build_command_jxl
from helpers.build_command import build_command_jxl_decompress
import subprocess
import os

# searches an optimal quality parameter (inverse compression rate) for given settings
def get_optimal_quality_param(input_path, output_path, **kwargs):
    highest_quality_possible = 100
    lowest_quality_possible = 0
    target_size = 1024

    # binary search for the optimal quality parameter.
    # If smallest and highest are consecutive numbers stop, else you run into a loop
    while highest_quality_possible >= lowest_quality_possible and highest_quality_possible - lowest_quality_possible > 1:
        current_quality = int((highest_quality_possible + lowest_quality_possible) // 2)

        if "quality_or_distance" in kwargs:
            if kwargs["quality_or_distance"] == "quality":
                command = build_command_jxl(input_path, output_path, quality=current_quality, **kwargs)
                print(command)
                subprocess.run(command, shell=True, executable="/bin/bash")
            else:
                # distance can be used instead of quality with 0 the least and 25 the highest compression rate.
                distance = (100 - current_quality) / 4.0
                command = build_command_jxl(input_path, output_path, distance=distance, **kwargs)
                print(command)
                subprocess.run(command, shell=True, executable="/bin/bash")
        else:
            command = build_command_jxl(input_path, output_path, quality=current_quality, **kwargs)
            print(command)
            subprocess.run(command, shell=True, executable="/bin/bash")

        modified_image_size = os.path.getsize(output_path)

        if modified_image_size <= target_size:
            lowest_quality_possible = current_quality
        else:
            current_quality = current_quality - 1
            highest_quality_possible = current_quality

    return lowest_quality_possible

def compress_to_jpeg_xl(input_path, output_path, output_path_png, **kwargs):
    # determine optimized compression ratio for a specific target size
    optimal_quality = get_optimal_quality_param(input_path, output_path, **kwargs)

    # JPEG XL can be used with either a quality parameter or a distance parameter
    if kwargs["quality_or_distance"] == "quality":
        command = build_command_jxl(input_path, output_path, quality=optimal_quality, **kwargs)
        print("Final command: " + command)
        subprocess.run(command, shell=True, executable="/bin/bash")
    else:
        # distance can be used instead of quality with 0 the least and 25 the highest compression rate.
        distance = (100 - optimal_quality) / 4.0
        command = build_command_jxl(input_path, output_path, distance=distance, **kwargs)
        print("Final command: " + command)
        subprocess.run(command, shell=True, executable="/bin/bash")

    # since FIQAT cannot process .jxl without extra steps -> decompress to .png
    command = build_command_jxl_decompress(output_path, output_path_png)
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
            compressed_image_path = os.path.join(output_subfolder_path, filename)[:-4] + ".jxl"
            compressed_image_path_png = os.path.join(output_subfolder_path, filename)[:-4] + "_compressed.png"

            if os.path.isfile(compressed_image_path_png) or os.path.isfile(compressed_image_path[:-4] + ".png"):
                continue

            compress_to_jpeg_xl(image_path, compressed_image_path, compressed_image_path_png, **kwargs)