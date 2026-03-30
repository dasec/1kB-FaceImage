import optuna
from compression_methods import webp
from helpers.get_similarity import get_similarity_for_dataset
import os
import paths
import CVLface.cvlface as cvlface

search_space = {
    # "preset": ["default", "photo", "picture"],
    "method": [0,1,2,3,4,5,6],
    # "segments": [1, 2, 3, 4],
    # "psnr": [10, 20, 30, 40, 50, 60],
    # "filter_strength": [10, 20, 30, 40, 50, 60],
    # "sharpness": [0,1,2,3,4,5,6,7],
    # "no_alpha": [True, False],
    # "sns": [10,20,30,40,50,60],
    # "sns2": [35,36,37,38,39,41,42,43,44,45],
    # "analysis_pass": [1,2,3,4,5,6,7,8,9,10],
    # "resolution": [56,64,75,80,96,125,144,150,160,180,200,224],
    # "preprocessing": ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"]
}

sampler = optuna.samplers.GridSampler(search_space)

adaface_model_webp = cvlface.CvlfaceFrAdapter()
adaface_model_webp.load_fr_feature_extractor_model()

def objective(trial):
    # Set standard values for resolution, preprocessing, and color
    resolution = 112
    preprocessing = "default"
    color = "color"  # alternative "gray" for grayscale

    # preset = trial.suggest_categorical("preset", ["default", "photo", "picture"])
    method = trial.suggest_categorical("method", [0,1,2,3,4,5,6])
    # segments = trial.suggest_categorical("segments", [1, 2, 3, 4])
    # psnr = trial.suggest_categorical("psnr", [10, 20, 30, 40, 50, 60])
    # filter_strength = trial.suggest_categorical("filter_strength", [10, 20, 30, 40, 50, 60])
    # sharpness = trial.suggest_categorical("sharpness", [0,1,2,3,4,5,6,7])
    # no_alpha = trial.suggest_categorical("no_alpha", [True, False])
    # sns = trial.suggest_categorical("sns", [10,20,30,40,50,60])
    # sns2 = trial.suggest_categorical("sns", [35,36,37,38,39,41,42,43,44,45])
    # analysis_pass = trial.suggest_categorical("analysis_pass", [1,2,3,4,5,6,7,8,9,10])
    # resolution = trial.suggest_categorical("resolution", [56,64,75,80,96,125,144,150,160,180,200,224])
    # preprocessing = trial.suggest_categorical("preprocessing", ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"])

    input_dir_for_compression = f"{paths.datasets_dir}/{color}/{resolution}/{preprocessing}/"
    output_dir_for_compression = f"{paths.compression_dir}/webp/{color}/{resolution}/{preprocessing}/"

    if not os.path.exists(input_dir_for_compression):
        print("Unable to find a suitable dataset for compression.")
        return None

    webp.process_dataset(input_dir_for_compression, output_dir_for_compression, method=method)

    return get_similarity_for_dataset(adaface_model_webp, f"{paths.datasets_dir}/{color}/112/default/", output_dir_for_compression, f"{paths.temp_dir}/webp/{color}/")

if __name__ == "__main__":
    study = optuna.create_study(
        study_name="method_color_1",
        storage="sqlite:///dashboards/webp.db",
        sampler=sampler,
        direction="maximize")
    study.optimize(objective, n_trials=7)
    best_params = study.best_params
    print(best_params)