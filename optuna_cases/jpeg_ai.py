import optuna
from compression_methods import jpeg_ai
from helpers.get_similarity import get_similarity_for_dataset
import os
import paths
import CVLface.cvlface as cvlface

search_space = {
    "resolution": [56,64,75,80,96,125,144,150,160,180,200,224],
    # "preprocessing": ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"]                                          "landmark_resized180"]
}

sampler = optuna.samplers.GridSampler(search_space)

adaface_model_jai = cvlface.CvlfaceFrAdapter()
adaface_model_jai.load_fr_feature_extractor_model()

def objective(trial):
    # Set standard values for resolution, preprocessing, and color
    resolution = 112
    preprocessing = "default"
    color = "color"  # alternative "gray" for grayscale

    resolution = trial.suggest_categorical("resolution", [56,64,75,80,96,125,144,150,160,180,200,224])
    # preprocessing = trial.suggest_categorical("preprocessing", ["mean", "blackout", "whiteout", "rectangle_mean", "frequency", "rectangle_frequency", "ofiq_landmarks"])

    input_dir_for_compression = f"{paths.datasets_dir}/{color}/{resolution}/{preprocessing}/"
    output_dir_for_compression = f"{paths.compression_dir}/jai/{color}/{resolution}/{preprocessing}/"

    if not os.path.exists(input_dir_for_compression):
        print("Unable to find a suitable dataset for compression.")
        return None

    jpeg_ai.evaluate_dataset(input_dir_for_compression, output_dir_for_compression)

    return get_similarity_for_dataset(adaface_model_jai, f"{paths.datasets_dir}/{color}/112/default/", output_dir_for_compression, f"{paths.temp_dir}/jai/{color}/")

if __name__ == "__main__":
    study = optuna.create_study(
        study_name="resolution_color_1",
        storage="sqlite:///dashboards/jai.db",
        sampler=sampler,
        direction="maximize")
    study.optimize(objective, n_trials=12)
    best_params = study.best_params
    print(best_params)