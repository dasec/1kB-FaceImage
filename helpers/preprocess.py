import fiqat
from pathlib import Path
import cv2

# Uses the fiqat to crop the image to the correct input size for face recognition
def preprocess_crop(input_image_path, output_image_path, resolution=112):
    image_path = Path(input_image_path)
    output_path = Path(output_image_path)
    face_detector_output: fiqat.FaceDetectorOutput = fiqat.detect_faces("fd/scrfd", image_path)
    primary_face_estimate = fiqat.estimate_primary_faces("pfe/sccpfe", face_detector_output)
    preprocessed_image = fiqat.preprocess_images("prep/simt", primary_face_estimate, image_size=(resolution,resolution))
    fiqat.save_image(output_path, preprocessed_image)

def preprocess_gray(input_image_path, output_image_path):
    image = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(output_image_path, image)
