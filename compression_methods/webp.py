from helpers.build_command import build_command_webp
import subprocess
import os

def compress_to_webp(input_path, output_path, **kwargs):
    # WebP CLI tool supports compression to a fixed target size
    command = build_command_webp(input_path, output_path, **kwargs)
    print("Final Settings: " + command)
    subprocess.run(command, shell=True, executable="/bin/bash")

    return

# Evaluate the settings for a dataset of the following structure:
# - dataset_folder
# | - folder_per_subject
# | | - images
def process_dataset(input_dir, output_dir, **kwargs):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for subfolder in os.listdir(input_dir):
        subfolder_path = os.path.join(input_dir, subfolder)
        output_subfolder_path = os.path.join(output_dir, subfolder)

        if not os.path.exists(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        for filename in os.listdir(subfolder_path):
            image_path = os.path.join(subfolder_path, filename)
            compressed_image_path = os.path.join(output_subfolder_path, filename)[:-4] + ".webp"

            compress_to_webp(image_path, compressed_image_path, **kwargs)