import cv2
import os
from pathlib import Path
import numpy as np
from OFIQzmq import ofiq_zmq
import fiqat


def blur_mean(inputpath, outputpath):
    image = cv2.imread(inputpath)
    image_mean = cv2.blur(image, (3, 3), 0)
    cv2.imwrite(outputpath, image_mean)

def blur_median(inputpath, outputpath):
    image = cv2.imread(inputpath)
    image_median = cv2.medianBlur(image, 3)
    cv2.imwrite(outputpath, image_median)

def blur_gaussian(inputpath, outputpath):
    image = cv2.imread(inputpath)
    image_laplace = cv2.GaussianBlur(image, (3, 3), 0)
    cv2.imwrite(outputpath, image_laplace)

def blur_mean_with_landmarks(inputpath, outputpath):
    kernel_size = (3, 3)
    image_path = Path(inputpath)

    # Detect face area
    face_detector_output: fiqat.FaceDetectorOutput = fiqat.detect_faces("fd/scrfd", image_path)
    primary_face_estimate = fiqat.estimate_primary_faces("pfe/sccpfe", face_detector_output)
    detected_face: fiqat.DetectedFace = primary_face_estimate.face_detector_output['detected_faces'][primary_face_estimate.index]
    fiqat_landmarks_np = np.array(detected_face['landmarks'])

    img = cv2.imread(inputpath)
    if img is None:
        raise FileNotFoundError(f"Bild {image_path} konnte nicht geladen werden.")

    h, w = img.shape[:2]

    # Estimate ROI
    x_min = max(int(fiqat_landmarks_np[:, 0].min() - w/5), 0)
    y_min = max(int(fiqat_landmarks_np[:, 1].min() - h/5), 0)
    x_max = min(int(fiqat_landmarks_np[:, 0].max() + w/5), w - 1)
    y_max = min(int(fiqat_landmarks_np[:, 1].max() + h/5), h - 1)

    # Mean-Filter (3x3)
    blurred = cv2.blur(img, kernel_size)

    # Create mask: foreground = 1, background = 0
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y_min:y_max, x_min:x_max] = 1

    # Extend mask to 3 channels
    mask_3ch = cv2.merge([mask, mask, mask])

    # Combine: foreground -> image, background -> white
    result = np.where(mask_3ch == 1, img, blurred)

    cv2.imwrite(outputpath, result)

def frequency_adjustment(input_image_path, output_image_path):
    img = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
    img = img.astype(np.float32) / 255.0  # Normalisieren [0,1]

    # Fourier-Transformation
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)  # DC-Komponente in die Mitte

    # Lowpass parameter
    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2

    high_cut = rows // 2 - rows // 20  # obere Grenzfrequenz (Pixel)

    # Create lowpass mask
    mask = np.zeros((rows, cols), np.float32)
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)
    mask[(dist <= high_cut)] = 1

    # Apply mask
    fshift_filtered = fshift * mask

    # Reverse fourier transformation
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    # Extend values to 0 to 255
    img_norm = cv2.normalize(img_back, None, 0, 1, cv2.NORM_MINMAX)
    img_uint8 = (img_norm * 255).astype(np.uint8)

    cv2.imwrite(output_image_path, img_uint8)

def frequency_and_landmarks(inputpath, outputpath):
    image_path = Path(inputpath)

    # Detect face area
    face_detector_output: fiqat.FaceDetectorOutput = fiqat.detect_faces("fd/scrfd", image_path)
    primary_face_estimate = fiqat.estimate_primary_faces("pfe/sccpfe", face_detector_output)
    detected_face: fiqat.DetectedFace = primary_face_estimate.face_detector_output['detected_faces'][
        primary_face_estimate.index]
    fiqat_landmarks_np = np.array(detected_face['landmarks'])

    img = cv2.imread(inputpath, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Bild {image_path} konnte nicht geladen werden.")

    h, w = img.shape[:2]

    # Estimate ROI
    x_min = max(int(fiqat_landmarks_np[:, 0].min() - w / 5), 0)
    y_min = max(int(fiqat_landmarks_np[:, 1].min() - h / 5), 0)
    x_max = min(int(fiqat_landmarks_np[:, 0].max() + w / 5), w - 1)
    y_max = min(int(fiqat_landmarks_np[:, 1].max() + h / 5), h - 1)

    # Create mask: foreground = 1, background = 0
    mask1 = np.zeros((h, w), dtype=np.uint8)
    mask1[y_min:y_max, x_min:x_max] = 1


    img_normed = img.astype(np.float32) / 255.0  # Normalisieren [0,1]

    # Fourier transformation
    f = np.fft.fft2(img_normed)
    fshift = np.fft.fftshift(f)  # DC-Komponente in die Mitte

    # Lowpass parameter
    rows, cols = img_normed.shape
    crow, ccol = rows // 2, cols // 2

    high_cut = rows // 2 - rows // 20  # obere Grenzfrequenz (Pixel)

    # Create lowpass mask
    mask = np.zeros((rows, cols), np.float32)
    y, x = np.ogrid[:rows, :cols]
    dist = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)
    mask[(dist <= high_cut)] = 1

    # Apply mask
    fshift_filtered = fshift * mask

    # Reverse fourier transformation
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)

    # Extend values to 0 to 255
    img_norm = cv2.normalize(img_back, None, 0, 1, cv2.NORM_MINMAX)
    img_uint8 = (img_norm * 255).astype(np.uint8)

    img_final = np.where(mask1 == 1, img, img_uint8)

    cv2.imwrite(outputpath, img_final)



def blackout_background(inputpath, outputpath):
    image_path = Path(inputpath)

    # Detect face area
    face_detector_output: fiqat.FaceDetectorOutput = fiqat.detect_faces("fd/scrfd", image_path)
    primary_face_estimate = fiqat.estimate_primary_faces("pfe/sccpfe", face_detector_output)
    detected_face: fiqat.DetectedFace = primary_face_estimate.face_detector_output['detected_faces'][primary_face_estimate.index]
    fiqat_landmarks_np = np.array(detected_face['landmarks'])

    img = cv2.imread(inputpath)
    if img is None:
        raise FileNotFoundError(f"Bild {image_path} konnte nicht geladen werden.")

    h, w = img.shape[:2]

    # Estimate ROI
    x_min = max(int(fiqat_landmarks_np[:, 0].min() - w/5), 0)
    y_min = max(int(fiqat_landmarks_np[:, 1].min() - h/5), 0)
    x_max = min(int(fiqat_landmarks_np[:, 0].max() + w/5), w - 1)
    y_max = min(int(fiqat_landmarks_np[:, 1].max() + h/5), h - 1)

    # Create mask: foreground = 1, background = 0
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y_min:y_max, x_min:x_max] = 1

    # Extend mask to 3 channels
    mask_3ch = cv2.merge([mask, mask, mask])

    # Combine: foreground -> image, background -> black
    result = np.where(mask_3ch == 1, img, 0)

    cv2.imwrite(outputpath, result)

def whiteout_background(inputpath, outputpath):
    image_path = Path(inputpath)

    # Detect face area
    face_detector_output: fiqat.FaceDetectorOutput = fiqat.detect_faces("fd/scrfd", image_path)
    primary_face_estimate = fiqat.estimate_primary_faces("pfe/sccpfe", face_detector_output)
    detected_face: fiqat.DetectedFace = primary_face_estimate.face_detector_output['detected_faces'][primary_face_estimate.index]
    fiqat_landmarks_np = np.array(detected_face['landmarks'])

    img = cv2.imread(inputpath)
    if img is None:
        raise FileNotFoundError(f"Bild {image_path} konnte nicht geladen werden.")

    h, w = img.shape[:2]

    # Estimate ROI
    x_min = max(int(fiqat_landmarks_np[:, 0].min() - w/5), 0)
    y_min = max(int(fiqat_landmarks_np[:, 1].min() - h/5), 0)
    x_max = min(int(fiqat_landmarks_np[:, 0].max() + w/5), w - 1)
    y_max = min(int(fiqat_landmarks_np[:, 1].max() + h/5), h - 1)

    # Create mask: foreground = 1, background = 0
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y_min:y_max, x_min:x_max] = 1

    # Extend mask to 3 channels
    mask_3ch = cv2.merge([mask, mask, mask])

    # Combine: foreground -> image, background -> white
    result = np.where(mask_3ch == 1, img, 255)

    cv2.imwrite(outputpath, result)

# This method was written by Mr. Schlett
def get_ofiq_landmark_mask(
    ofiq_output: dict,
    input_image: fiqat.InputImage,
) -> np.ndarray:
  """
  Creates and returns a boolean facial area mask
  based on the OFIQ "face_landmarks" output
  for the corresponding input image.
  """
  landmark_type, landmark_points = ofiq_output["face_landmarks"]
  landmark_type = ofiq_zmq.OfiqLandmarkType(landmark_type)
  assert landmark_type == ofiq_zmq.OfiqLandmarkType.LM_98, landmark_type
  landmark_points = [ofiq_zmq.OfiqLandmarkPoint(*landmark_point) for landmark_point in landmark_points]
  assert len(landmark_points) == 98, len(landmark_points)
  outline_landmark_points = [*landmark_points[0:33], *landmark_points[46:41:-1], *landmark_points[37:32:-1]]
  # - #
  input_image = fiqat.load_input_image(input_image, fiqat.ImageChannelType.BGR)
  mask = np.zeros(input_image.image.shape[:2], dtype=np.uint8)
  cv2.fillPoly(mask, pts=[np.array(outline_landmark_points, dtype=np.int32)], color=255)
  mask = mask != 0
  return mask

def blur_background_ofiq_landmarks(inputpath, outputpath, ofiq_zmq):
    input_path = Path(inputpath)

    ofiq_output = ofiq_zmq.process_image(input_path)

    if ofiq_output is None:
        # NOTE This can happen if OFIQ cannot properly process the given image.
        print("- OFIQ failed to return output:", input_path)
    else:
        image = cv2.imread(inputpath)
        ofiq_landmark_mask = get_ofiq_landmark_mask(ofiq_output, image)
        blurred = cv2.blur(image, (3, 3))
        result = image.copy()
        result[~ofiq_landmark_mask] = blurred[~ofiq_landmark_mask]

        cv2.imwrite(outputpath, result)


def apply_manipulation_on_dataset(input_dir, output_dir, blur, ofiq_instance=None):
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)

    for subfolder in os.listdir(input_dir):
        input_subfolder_path = os.path.join(input_dir, subfolder)
        output_subfolder_path = os.path.join(output_dir, subfolder)

        if not os.path.isdir(output_subfolder_path):
            os.makedirs(output_subfolder_path)

        for image_file in os.listdir(input_subfolder_path):
            input_image_path = os.path.join(input_subfolder_path, image_file)
            output_image_path = os.path.join(output_subfolder_path, image_file)

            if blur == "mean":
                blur_mean(input_image_path, output_image_path)
            elif blur == "median":
                blur_median(input_image_path, output_image_path)
            elif blur == "gaussian":
                blur_gaussian(input_image_path, output_image_path)
            elif blur == "rectangle_mean":
                blur_mean_with_landmarks(input_image_path, output_image_path)
            elif blur == "frequency":
                frequency_adjustment(input_image_path, output_image_path)
            elif blur == "blackout":
                blackout_background(input_image_path, output_image_path)
            elif blur == "whiteout":
                whiteout_background(input_image_path, output_image_path)
            elif blur == "rectangle_frequency":
                frequency_and_landmarks(input_image_path, output_image_path)
            elif blur == "ofiq_landmarks":
                blur_background_ofiq_landmarks(input_image_path, output_image_path, ofiq_instance)
            else:
                print(blur + " not found")
