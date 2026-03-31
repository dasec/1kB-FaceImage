import optuna
from compression_methods import heif
from helpers.get_similarity import get_similarity_for_dataset
import os
import paths
import CVLface.cvlface as cvlface

search_space = {
    # "bit_depth": [8, 10, 12],
    # "no_alpha": [True, False],
    "chroma_downsampling": ["nearest-neighbor", "average", "sharp-yuv"],
    # "cut_tiles": [32, 64, 112],
    # "resolution": [56,64,75,80,96,125,144,150,160,180,200,224],
    # "preprocessing": ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"]                                          "landmark_resized96"]
}

sampler = optuna.samplers.GridSampler(search_space)

adaface_model_heif = cvlface.CvlfaceFrAdapter()
adaface_model_heif.load_fr_feature_extractor_model()

def objective(trial):
    # Set standard values for resolution, preprocessing, and color
    resolution = 112
    preprocessing = "default"
    color = "color"  # alternative "gray" for grayscale

    # bit_depth = trial.suggest_categorical("bit_depth", [8, 10, 12])
    # no_alpha = trial.suggest_categorical("no_alpha", [False, True])
    chroma_downsampling = trial.suggest_categorical("chroma_downsampling", ["nearest-neighbor", "average", "sharp-yuv"])
    # cut_tiles = trial.suggest_categorical("cut_tiles", [32, 64, 112])
    # resolution = trial.suggest_categorical("resolution", [56,64,75,80,96,125,144,150,160,180,200,224])
    # preprocessing = trial.suggest_categorical("preprocessing", ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"])

    input_dir_for_compression = f"{paths.datasets_dir}/{color}/{resolution}/{preprocessing}/"
    output_dir_for_compression = f"{paths.compression_dir}/heif/{color}/{resolution}/{preprocessing}/"

    if not os.path.exists(input_dir_for_compression):
        print("Unable to find a suitable dataset for compression.")
        return None

    heif.evaluate_dataset(input_dir_for_compression, output_dir_for_compression, chroma_downsampling=chroma_downsampling)

    return get_similarity_for_dataset(adaface_model_heif, f"{paths.datasets_dir}/{color}/112/default/", output_dir_for_compression, f"{paths.temp_dir}/heif/{color}/")

if __name__ == "__main__":
    study = optuna.create_study(
        study_name="chroma_downsampling_color_1",
        storage="sqlite:///dashboards/heif.db",
        sampler=sampler,
        direction="maximize")
    study.optimize(objective, n_trials=3)
    best_params = study.best_params
    print(best_params)