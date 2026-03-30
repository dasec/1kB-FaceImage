import optuna
from compression_methods import jpeg_xl
from helpers.get_similarity import get_similarity_for_dataset
import os
import paths
import CVLface.cvlface as cvlface

search_space = {
    # "quality_or_distance": ["quality", "distance"],
    "effort": [1,2,3,4,5,6,7,8,9,10],
    # "compress_boxes": [0, 1],
    # "brotli_effort": [0,1,2,3,4,5,6,7,8,9,10,11],
    # "override_bit_depth": [8, 10, 12, 16],
    # "resampling": [-1, 1, 2, 4, 8],
    # "progressive": [True, False],
    # "resolution": [56,64,75,80,96,125,144,150,160,180,200,224],
    # "preprocessing": ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"]                                          "landmark_resized64"]
}

sampler = optuna.samplers.GridSampler(search_space)

adaface_model_jxl = cvlface.CvlfaceFrAdapter()
adaface_model_jxl.load_fr_feature_extractor_model()

def objective(trial):
    # Set standard values for resolution, preprocessing, and color
    resolution = 112
    preprocessing = "default"
    color = "color"  # alternative "gray" for grayscale

    # quality_or_distance = trial.suggest_categorical("quality_or_distance", ["quality", "distance"])
    effort = trial.suggest_categorical("effort", [1,2,3,4,5,6,7,8,9,10])
    # compress_boxes = trial.suggest_categorical("compress_boxes", [0, 1])
    # brotli_effort = trial.suggest_categorical("brotli_effort", [0,1,2,3,4,5,6,7,8,9,10,11])
    # override_bit_depth = trial.suggest_categorical("override_bit_depth", [8, 10, 12, 16])
    # resampling = trial.suggest_categorical("resampling", [-1, 1, 2, 4, 8])
    # progressive = trial.suggest_categorical("progressive", [True, False])
    # resolution = trial.suggest_categorical("resolution", [56,64,75,80,96,125,144,150,160,180,200,224])
    # preprocessing = trial.suggest_categorical("preprocessing", ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"])

    input_dir_for_compression = f"{paths.datasets_dir}/{color}/{resolution}/{preprocessing}/"
    output_dir_for_compression = f"{paths.compression_dir}/jxl/{color}/{resolution}/{preprocessing}/"

    if not os.path.exists(input_dir_for_compression):
        print("Unable to find a suitable dataset for compression.")
        return None

    jpeg_xl.evaluate_dataset(input_dir_for_compression, output_dir_for_compression, quality_or_distance="quality", effort=effort)

    return get_similarity_for_dataset(adaface_model_jxl, f"{paths.datasets_dir}/{color}/112/default/", output_dir_for_compression, f"{paths.temp_dir}/jxl/{color}/")

if __name__ == "__main__":
    study = optuna.create_study(
        study_name="effort_color_1",
        storage="sqlite:///dashboards/jxl.db",
        sampler=sampler,
        direction="maximize")
    study.optimize(objective, n_trials=10)
    best_params = study.best_params
    print(best_params)