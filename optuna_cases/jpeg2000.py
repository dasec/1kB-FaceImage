import optuna
from compression_methods import jpeg2000
from helpers.get_similarity import get_similarity_for_dataset
import os
import paths
import CVLface.cvlface as cvlface

search_space = {
    "psnr_vs_ratio": ["psnr", "ratio"],
    # "progression_order": ["LRCP", "RLCP", "PCRL", "CPRL"],
    # "tile_width": [32, 64, 112],
    # "tile_height": [32, 64, 112],
    # "block_width": [32, 64, 112],
    # "block_height": [32, 64, 112],
    # "number_of_resolutions": [1,2,3,4,5,6,7],
    # "resolution": [56,64,75,80,96,125,144,150,160,180,200,224],
    # "preprocessing": ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"]
}

sampler = optuna.samplers.GridSampler(search_space)

adaface_model_j2k = cvlface.CvlfaceFrAdapter()
adaface_model_j2k.load_fr_feature_extractor_model()

def objective(trial):
    # Set standard values for resolution, preprocessing, and color
    resolution = 112
    preprocessing = "default"
    color = "color"  # alternative "gray" for grayscale

    psnr_vs_ratio = trial.suggest_categorical("psnr_vs_ratio", ["psnr", "ratio"]) # winner ratio
    # progression_order = trial.suggest_categorical("progression_order", ["LRCP", "RLCP", "PCRL", "CPRL"]) # no influence
    # tile_width = trial.suggest_categorical("tile_width", [32, 64, 112])
    # tile_height = trial.suggest_categorical("tile_height", [32, 64, 112])
    # block_width = trial.suggest_categorical("block_width", [32, 64, 112])
    # block_height = trial.suggest_categorical("block_height", [32, 64, 112])
    # number_of_resolutions = trial.suggest_categorical("number_of_resolutions", [1,2,3,4,5,6,7])
    # resolution = trial.suggest_categorical("resolution", [56,64,75,80,96,125,144,150,160,180,200,224])
    # preprocessing = trial.suggest_categorical("preprocessing", ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"])

    input_dir_for_compression = f"{paths.datasets_dir}/{color}/{resolution}/{preprocessing}/"
    output_dir_for_compression = f"{paths.compression_dir}/j2k/{color}/{resolution}/{preprocessing}/"

    if not os.path.exists(input_dir_for_compression):
        print("Unable to find a suitable dataset for compression.")
        return None

    jpeg2000.evaluate_dataset(input_dir_for_compression, output_dir_for_compression, psnr_vs_ratio=psnr_vs_ratio)

    return get_similarity_for_dataset(adaface_model_j2k, f"{paths.datasets_dir}/{color}/112/default/", output_dir_for_compression, f"{paths.temp_dir}/j2k/{color}/")

if __name__ == "__main__":
    study = optuna.create_study(
        study_name="psnr_or_ratio_color_1",
        storage="sqlite:///dashboards/j2k.db",
        sampler=sampler,
        direction="maximize")
    study.optimize(objective, n_trials=2)
    best_params = study.best_params
    print(best_params)