from functools import partial

import optuna
import yaml
from hydra.utils import instantiate
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score

with open("docs/notebooks/confs/pipelinetest.yaml", "r") as file:
    data = yaml.safe_load(file)

data = data["model_steps"]


# Function to recursively find all hyperparameters
def find_hyperparameters(data, path=""):
    hyperparameters = {}
    for key, value in data.items():
        new_path = f"{path}__{key}" if path else key
        if key == "hyperparameters":
            hyperparameters[new_path] = value.copy()
        elif isinstance(value, dict):
            hyperparameters.update(find_hyperparameters(value, new_path))
    return hyperparameters


# Your hyperparameters dictionary
hyperparameters = find_hyperparameters(data)
# Generate dummy data
X, y = make_classification(
    n_samples=100000, n_features=10, n_informative=8, n_classes=2, random_state=42
)


def set_hyperparameters(data, new_values, path=""):
    if isinstance(data, dict):
        for key, value in data.items():
            new_path = f"{path}__{key}" if path else key

            if new_path in new_values:
                data[key] = new_values[new_path]
            else:
                set_hyperparameters(value, new_values, new_path)
    elif isinstance(data, list):
        for i, value in enumerate(data):
            new_path = f"{path}[{i}]"
            set_hyperparameters(value, new_values, new_path)
    return data


def objective(trial, hyperparameters=hyperparameters):
    trial_params = {}

    def set_trial_params(trial, hyperparameters):
        trial_params = {}
        for path, params in hyperparameters.items():
            for param, values in params.items():
                trial_name = f"{path}__{param}"
                if values["trial_type"] == "bool":
                    trial_params[trial_name] = trial.suggest_categorical(
                        trial_name, [True, False]
                    )
                elif values["trial_type"] == "int_":
                    trial_params[trial_name] = trial.suggest_int(
                        trial_name, *values["search_space"]
                    )
                elif values["trial_type"] == "str":
                    trial_params[trial_name] = trial.suggest_categorical(
                        trial_name, values["search_space"]
                    )
                else:
                    trial_params[trial_name] = values["default_value"]

        return trial_params

    trial_params = set_trial_params(trial, hyperparameters)
    new_data = set_hyperparameters(data, trial_params)
    model = instantiate(new_data)
    print("Fit model")
    model.fit(X, y)
    print("Predict model")
    pred = model.predict(X)
    accuracy = accuracy_score(y, pred)
    return accuracy


# Create a study
study = optuna.create_study(direction="maximize")

# Optimize the study
study.optimize(partial(objective, hyperparameters=hyperparameters), n_trials=100)
