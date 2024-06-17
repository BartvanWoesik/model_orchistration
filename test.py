import yaml  # type: ignore

from model_chassis.model_pipeline.pipelinemold import PipelineMold

with open("docs/notebooks/confs/pipelinetest.yaml", "r") as file:
    data = yaml.safe_load(file)

mold = PipelineMold(data["model_steps"])
pipeline = mold.get_pipeline()
print(pipeline)

mold.find_hyperparameters(data["model_steps"])

mold.find_default_hyperparameters(data["model_steps"])
