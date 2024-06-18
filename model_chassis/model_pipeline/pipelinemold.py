from copy import deepcopy
from typing import Any

from hydra.utils import instantiate
from omegaconf.dictconfig import DictConfig

from model_chassis.model_pipeline.paramcollect import ParamCollectorBase

DEFAULT_KEY = "default_value"
HYPERPARAMETERS_KEY = "hyperparameters"

# Todo: This is now actuallty the param collector and thus should be renamed so
# This means we still have to create a pipelinemold, also the paramcollector should inherrit from a paramcollector interface, so we can easily change the config structure
# Without the rest of the code breaking.
# Also modelstepmold is neaceasry, but will only be used in test situations.


class PipelineMold:
    """
    A class representing a pipeline mold.

    Attributes:
        hyperparameters (dict): The hyperparameters for the pipeline.
        model_config (dict): The model configuration for the pipeline.

    Methods:
        __init__(self, config, default=True): Initializes a new instance of the PipelineMold class.
        get_pipeline(self): Returns the instantiated pipeline.
        find_hyperparameters(self, config, path=""): Recursively finds all hyperparameters in the configuration.
        find_default_hyperparameters(self, config, path=""): Finds the default hyperparameters in the configuration.
        set_hyperparameters(self, config, new_values, path=""): Sets the hyperparameters in the configuration with new values.
    """

    def __init__(self, config, collector: ParamCollectorBase):
        """
        Initializes a new instance of the PipelineMold class.

        Args:
            config (dict): The configuration for the pipeline.
            default (bool, optional): Indicates whether to use default hyperparameters. Defaults to True.
        """
        self._config = deepcopy(config)
        self.hyperparameters = collector.get_default_hyperparameters(self._config)
        # Because the recursrive behavior we need to pass the arguments here
        self.model_config = self.set_hyperparameters(self._config, self.hyperparameters)

    def set_hyperparameters(
        self, config: dict[str, Any], new_values: dict[str, Any], path=""
    ):
        """
        Sets the hyperparameters in the configuration with new values.

        Args:
            config (dict or list): The configuration to update.
            new_values (dict): The new values for the hyperparameters.
            path (str, optional): The current path in the configuration. Defaults to "".

        Returns:
            dict or list: The updated configuration.
        """
        if isinstance(config, dict | DictConfig):
            for key, value in config.items():
                new_path = f"{path}/{key}" if path else key
                if new_path in new_values:
                    config[key] = new_values[new_path]
                else:
                    self.set_hyperparameters(value, new_values, new_path)
        elif isinstance(config, list):
            for i, value in enumerate(config):
                new_path = f"{path}[{i}]"
                self.set_hyperparameters(value, new_values, new_path)
        return config

    def get_pipeline(self):
        """
        Returns the instantiated pipeline.

        Returns:
            object: The instantiated pipeline.
        """
        return instantiate(self.model_config)
