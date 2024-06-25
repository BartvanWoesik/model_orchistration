import hydra
from sklearn.datasets import make_classification

from model_chassis.model_pipeline.paramcollect import ParamCollector
from model_chassis.model_tuning.optuna_objective import OptunaTuning
from model_chassis.modelorch import ModelOrchestrator

# Generate dummy data
X, y = make_classification(
    n_samples=10000, n_features=10, n_informative=5, n_classes=2, random_state=42
)

# Print the shape of the data
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

# Get hydra instance and read config
hydra.core.global_hydra.GlobalHydra.instance().clear()
hydra.initialize(config_path="../docs/notebooks/confs", version_base="1.1")
cfg = hydra.compose(config_name="pipelinetest.yaml")


t = ModelOrchestrator(cfg["model_steps"], ParamCollector(), "test", OptunaTuning)
print(t)

print(t.pipeline)

t.collector.get_default_hyperparameters(cfg["model_steps"])

t.create_meta_data()

t.store_model_meta_data()

t.tune(X, y)
