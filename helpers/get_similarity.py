import os
import PIL
import fiqat
from pathlib import Path
import helpers.storage as storage

# Calculate the similarity of two face images using cvlface face recognition algorithm
def get_similarity_adaface(cvlface_fr, input_path_image_original, input_path_image_compressed, output_dir):
    input1 = PIL.Image.open(input_path_image_original)
    input2 = PIL.Image.open(input_path_image_compressed)
    output_dir = Path(output_dir) if output_dir is not None else None

    image_paths = [input1, input2]
    primary_face_estimates = [
        fiqat.estimate_primary_faces('pfe/sccpfe', face_detector_output)
        for face_detector_output in fiqat.detect_faces('fd/scrfd', image_paths)
    ]
    # - # Apply preprocessing via FIQAT:
    for image_path, primary_face_estimate in zip(image_paths, primary_face_estimates):
        primary_face_estimate: fiqat.PrimaryFaceEstimate
        # NOTE This is not required here, but it would be if the path had changed
        #      (e.g. if the primary_face_estimate data were serialized and later loaded, the image path could have changed):
        primary_face_estimate.face_detector_output['input_image'] = image_path
    prep_image_paths = []
    for i, prep_image in enumerate(
            fiqat.preprocess_images(
                'prep/simt',
                primary_face_estimates,
                image_size=fiqat.ImageSize(112, 112),
            )):
        output_path = output_dir / f'FIQAT-preprocessed-image-{i}.png'
        fiqat.save_image(output_path, prep_image)
        prep_image_paths.append(output_path)
    # - # Run the new FR feature extraction (cvlface_fr):
    fr_feature_vectors = []
    for primary_face_estimate, prep_image_path in zip(primary_face_estimates, prep_image_paths):
        # NOTE In contrast to e.g. FIQAT's included ArcFace feature extractor,
        #      this requires direct landmark input in addition to the image input,
        #      which here are provided via the previously computed primary_face_estimate.
        fr_feature_vector = cvlface_fr.extract_feature_vector(
            primary_face_estimate=primary_face_estimate,
            prep_image_path=prep_image_path,
        )
        fr_feature_vectors.append(fr_feature_vector)
    # - # Compute the similarity score via FIQAT (as for ArcFace):
    fr_feature_vector_pair = (fr_feature_vectors[0], fr_feature_vectors[1])
    return fiqat.compute_comparison_scores('csc/arcface', fr_feature_vector_pair)

# Calculate all similarity scores for two datasets, which have been stored in a database using helpers.storage.process_dataset_for_storage
def calculate_similarity_scores(input_dir_compressed, input_path_storage_compressed, input_dir_original, input_path_storage_original):
    compressed_images = storage.load_storage(input_dir_compressed, input_path_storage_compressed)
    original_images = storage.load_storage(input_dir_original, input_path_storage_original)

    mated_scores = []
    non_mated_scores = []
    self_scores = []

    for img_c in compressed_images:
        name_c = str(img_c["path"].with_suffix(""))
        subject_c = img_c["subject"]
        feat_c: fiqat.FeatureVector = img_c["feature_vector"]

        for img_o in original_images:
            name_o = str(img_o["path"].with_suffix(""))
            subject_o = img_o["subject"]
            feat_o: fiqat.FeatureVector = img_o["feature_vector"]

            score = fiqat.compute_comparison_scores(
                "csc/arcface",
                (feat_c, feat_o)
            )

            # Classification
            if subject_c != subject_o:
                non_mated_scores.append(score)
                if score > 0.5:
                    print(subject_c, subject_o, score, name_c, name_o)
            else:
                if name_c == name_o:
                    self_scores.append(score)
                else:
                    mated_scores.append(score)
                    if score < 0.5:
                        print(subject_c, subject_o, score, name_c, name_o)

    return mated_scores, non_mated_scores, self_scores

# Calculates the average similarity score for a given dataset
def get_similarity_for_dataset(model, original_dataset_path, compressed_dataset_path, output_dir):
    average_similarity_score = 0.0
    images_processed = 0

    original_dataset_path = Path(original_dataset_path)
    compressed_dataset_path = Path(compressed_dataset_path)

    for subfolder in os.listdir(original_dataset_path):
        original_subfolder_path = os.path.join(original_dataset_path, subfolder)
        compressed_subfolder_path = os.path.join(compressed_dataset_path, subfolder)

        for file in os.listdir(original_subfolder_path):
            # build the original image path
            original_image_path = os.path.join(original_subfolder_path, file)

            # build the compressed image path (case it has been already decompressed)
            compressed_image_path_decompressed = os.path.join(compressed_subfolder_path, file[:-4] + "_compressed.png")

            # build the compressed image path (case it is still in compressed form -> suffix is not known)
            compressed_image_path = os.path.join(compressed_subfolder_path, file[:-3])

            subdir_files = os.listdir(compressed_subfolder_path)
            file_paths = []

            # search the corresponding compressed image using the constructed path
            for image_file in subdir_files:
                file_paths.append(os.path.join(compressed_subfolder_path, image_file))

            files = [f for f in file_paths if f.startswith(compressed_image_path)]

            if os.path.isfile(compressed_image_path_decompressed):
                compressed_image_path = compressed_image_path_decompressed
            elif files:
                compressed_image_path = files[0]
            else:
                compressed_image_path = None

            # only execute comparison, if the corresponding compressed image was found
            if compressed_image_path:
                average_similarity_score += get_similarity_adaface(model, original_image_path, compressed_image_path, output_dir)
                images_processed += 1

    return average_similarity_score / images_processed