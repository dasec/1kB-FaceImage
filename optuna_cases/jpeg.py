import optuna
from compression_methods import jpeg
from helpers.get_similarity import get_similarity_for_dataset
import os
import paths
import CVLface.cvlface as cvlface

search_space = {
    "smooth": [0,10,20,30,40,50,60,70,80,90,100],
    # "smooth2": [45,46,47,48,49,50,51,52,53,54,55],
    # "grayscale": [True, False],
    # "rgb": [True, False],
    # "optimize": [True, False],
    # "progressive": [True, False],
    # "arithmetic": [True, False],
    # "resolution": [56,64,75,80,96,125,144,150,160,180,200,224],
    # "preprocessing": ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"]
}

sampler = optuna.samplers.GridSampler(search_space)

adaface_model_jpeg = cvlface.CvlfaceFrAdapter()
adaface_model_jpeg.load_fr_feature_extractor_model()


def objective(trial):
    # Set standard values for resolution, preprocessing, and color
    resolution = 112
    preprocessing = "default"
    color = "gray"

    smooth = trial.suggest_categorical("smooth", [0,10,20,30,40,50,60,70,80,90,100])
    # smooth2 = trial.suggest_categorical("smooth", [45,46,47,48,49,50,51,52,53,54,55])
    # grayscale = trial.suggest_categorical("grayscale", [True, False])
    # rgb = trial.suggest_categorical("rgb", [True, False])
    # optimize = trial.suggest_categorical("optimize", [True, False])
    # progressive = trial.suggest_categorical("progressive", [True, False])
    # arithmetic = trial.suggest_categorical("arithmetic", [True, False])
    # resolution = trial.suggest_categorical("resolution", [56,64,75,80,96,125,144,150,160,180,200,224])
    # preprocessing = trial.suggest_categorical("preprocessing", ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"])

    input_dir_for_compression = f"{paths.datasets_dir}/{color}/{resolution}/{preprocessing}/"
    output_dir_for_compression = f"{paths.compression_dir}/jpeg/{color}/{resolution}/{preprocessing}/"

    if not os.path.exists(input_dir_for_compression):
        print("Unable to find a suitable dataset for compression.")
        return None

    jpeg.evaluate_dataset(input_dir_for_compression, output_dir_for_compression, grayscale=True, smooth=smooth)

    return get_similarity_for_dataset(adaface_model_jpeg, f"{paths.datasets_dir}/{color}/112/default/", output_dir_for_compression, f"{paths.temp_dir}/jpeg/{color}/")

if __name__ == "__main__":
    study = optuna.create_study(
        study_name="smooth_gray_1",
        storage="sqlite:///dashboards/jpeg.db",
        sampler=sampler,
        direction="maximize")
    study.optimize(objective, n_trials=11)
    best_params = study.best_params
    print(best_params)