import optuna
from compression_methods import avif
from helpers.get_similarity import get_similarity_for_dataset
import os
import paths
import CVLface.cvlface as cvlface

search_space = {
    # "speed": [0,1,2,3,4,5,6,7,8,9,10],
    "yuv_format": ["444","422","420","400"],
    # "depth": [8, 10, 12],
    # "range": ["f", "l"],
    # "progressive": [True, False],
    # "sharp_yuv": [True, False],
    # "premultiply": [True, False],
    # "tile_rows": [0,1,2,3,4,5,6],
    # "tile_cols": [0,1,2,3,4,5,6],
    # "resolution": [56,64,75,80,96,125,144,150,160,180,200,224],
    # "preprocessing": ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"]
}

sampler = optuna.samplers.GridSampler(search_space)

adaface_model_avif = cvlface.CvlfaceFrAdapter()
adaface_model_avif.load_fr_feature_extractor_model()

def objective(trial):
    # Set standard values for resolution, preprocessing, and color
    resolution = 112
    preprocessing = "default"
    color = "color" # alternative "gray" for grayscale

    # speed = trial.suggest_categorical("speed", [0,1,2,3,4,5,6,7,8,9,10])
    yuv_format = trial.suggest_categorical("yuv_format", ["444","422","420","400"])
    # depth = trial.suggest_categorical("depth", [8, 10, 12])
    # range = trial.suggest_categorical("range", ["f", "l"])
    # progressive = trial.suggest_categorical("progressive", [False, True])
    # sharp_yuv = trial.suggest_categorical("sharp_yuv", [False, True])
    # tile_rows = trial.suggest_categorical("tile_rows", [0,1,2,3,4,5,6])
    # tile_cols = trial.suggest_categorical("tile_cols", [0,1,2,3,4,5,6])
    # premultiply = trial.suggest_categorical("premultiply", [True, False])
    # resolution = trial.suggest_categorical("resolution", [56,64,75,80,96,125,144,150,160,180,200,224])
    # preprocessing = trial.suggest_categorical("preprocessing", ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"])


    input_dir_for_compression = f"{paths.datasets_dir}/{color}/{resolution}/{preprocessing}/"
    output_dir_for_compression = f"{paths.compression_dir}/avif/{color}/{resolution}/{preprocessing}/"


    if not os.path.exists(input_dir_for_compression):
        print("Unable to find a suitable dataset for compression.")
        return None

    avif.evaluate_dataset(input_dir_for_compression, output_dir_for_compression, yuv_format=yuv_format)

    return get_similarity_for_dataset(adaface_model_avif, f"{paths.datasets_dir}/{color}/112/default/", output_dir_for_compression, f"{paths.temp_dir}/avif/{color}/")

if __name__ == "__main__":
    study = optuna.create_study(
        study_name="yuv_format_color_1",
        storage="sqlite:///dashboards/avif.db",
        sampler=sampler,
        direction="maximize")
    study.optimize(objective, n_trials=4)
    best_params = study.best_params
    print(best_params)