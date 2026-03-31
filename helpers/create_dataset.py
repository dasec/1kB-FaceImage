import os
from pathlib import Path
import cv2
import fiqat
import helpers.preprocess
import shutil


def create_cropped_dataset(input_dir, output_dir):
    # the dataset should be structured as follows:
    # - dataset-folder
    # |  - sub-folders (one per individual)
    # |  |  - face images
    for subfolder in os.listdir(input_dir):
        subfolder_path = input_dir + "/" + subfolder
        subfolder_output_path = output_dir + "/" + subfolder
        for image_file in os.listdir(subfolder_path):
            image_file_path = subfolder_path + "/" + image_file
            image_file_output_path = subfolder_output_path + "/" + image_file
            helpers.preprocess.preprocess_crop(image_file_path, image_file_output_path)

def create_resized_dataset(input_dir, output_dir, size):
    input_dir_path = Path(input_dir)
    output_dir_path = Path(output_dir)

    if not os.path.isdir(output_dir_path):
        os.makedirs(output_dir_path)

    for subfolder in os.listdir(input_dir):
        input_subfolder_path = os.path.join(input_dir_path, subfolder)
        output_subfolder_path = os.path.join(output_dir_path, subfolder)

        if not os.path.isdir(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        for image_file in os.listdir(input_subfolder_path):
            input_image_path = Path(os.path.join(input_subfolder_path, image_file))
            output_image_path = Path(os.path.join(output_subfolder_path, image_file))

            face_detector_output = fiqat.detect_faces('fd/scrfd', input_image_path)
            primary_face_estimate = fiqat.estimate_primary_faces('pfe/sccpfe', face_detector_output)
            preprocessed_image = fiqat.preprocess_images('prep/simt', primary_face_estimate, image_size=fiqat.ImageSize(size, size))
            fiqat.save_image(output_image_path, preprocessed_image)


def create_grayscale_dataset(input_dir, output_dir):
    input_dir_path = Path(input_dir)
    output_dir_path = Path(output_dir)

    if not os.path.isdir(output_dir_path):
        os.makedirs(output_dir_path)

    for subfolder in os.listdir(input_dir):
        input_subfolder_path = os.path.join(input_dir_path, subfolder)
        output_subfolder_path = os.path.join(output_dir_path, subfolder)

        if not os.path.isdir(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        for image_file in os.listdir(input_subfolder_path):
            input_image_path = os.path.join(input_subfolder_path, image_file)
            output_image_path = os.path.join(output_subfolder_path, image_file)

            image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(output_image_path, image)


def merge_datasets(src1, src2, dest):
    """
    Merged zwei Ordner (src1, src2) in einen Zielordner (dest).
    Unterordner mit gleichem Namen werden zusammengeführt.
    """

    # Alle Quellordner in eine Liste
    sources = [src1, src2]

    for src in sources:
        for root, dirs, files in os.walk(src):
            # relativer Pfad ab src
            rel_path = os.path.relpath(root, src)

            # Zielpfad
            target_dir = os.path.join(dest, rel_path)

            # Zielordner erstellen, falls nötig
            os.makedirs(target_dir, exist_ok=True)

            # Dateien kopieren
            for file in files:
                if file.endswith(".png"):
                    src_file = os.path.join(root, file)
                    dst_file = os.path.join(target_dir, file)

                    # Wenn Datei schon existiert → nicht überschreiben
                    if os.path.exists(dst_file):
                        continue

                    shutil.copy2(src_file, dst_file)

def rename_dataset(input_dir):
    input_dir_path = Path(input_dir)

    for subfolder in os.listdir(input_dir):
        input_subfolder_path = os.path.join(input_dir_path, subfolder)

        for image_file in os.listdir(input_subfolder_path):
            image_file_path = os.path.join(input_subfolder_path, image_file)

            if image_file_path.endswith("_compressed.png"):
                renamed_path = image_file_path[:-15] + ".png"
                os.rename(image_file_path, renamed_path)

if __name__ == "__main__":
    input_dir = "/home/paul/Thesis/output/jxl/color/2/"
    output_dir = "/home/paul/Temp/jxl/color/edc/"

    merge_datasets(input_dir, output_dir, output_dir)


