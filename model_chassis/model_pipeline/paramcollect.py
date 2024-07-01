from abc import ABC, abstractmethod
from typing import Any

from omegaconf.dictconfig import DictConfig


class ParamCollectorBase(ABC):
    @abstractmethod
    def get_hyperparameter_space(self, config: dict[str, Any], path=""):
        pass

    @abstractmethod
    def get_default_hyperparameters(self, config: dict[str, Any], path=""):
        pass


class ParamCollector(ParamCollectorBase):
    DEFAULT_KEY = "default_value"
    HYPERPARAMETERS_KEY = "hyperparameters"

    def _path_constructor(self, path, key):
        return f"{path}__{key}" if path else key

    def _extract_default_from_dict(self, value):
        return {
            k: v[self.DEFAULT_KEY] for k, v in value.items() if self.DEFAULT_KEY in v
        }

    def get_hyperparameter_space(self, config: dict[str, Any] | DictConfig, path=""):
        """
        Recursively finds all hyperparameters in the configuration.

        Args:
            config (dict): The configuration to search for hyperparameters.
            path (str, optional): The current path in the configuration. Defaults to "".

        Returns:
            dict: A dictionary containing all the found hyperparameters.
        """
        hyperparameters = {}
        for key, value in config.items():
            if isinstance(key, bytes):
                raise ValueError(f"Key {key!r} cannot be bytes, use string format")
            new_path = self._path_constructor(path, key)
            if key == self.HYPERPARAMETERS_KEY:
                hyperparameters[new_path] = value.copy()
            elif isinstance(value, dict | DictConfig):
                hyperparameters.update(self.get_hyperparameter_space(value, new_path))
        return hyperparameters

    def get_default_hyperparameters(self, config: dict[str, Any] | DictConfig, path=""):
        """
        Finds the default hyperparameters in the configuration.

        Args:
            config (dict): The configuration to search for default hyperparameters.
            path (str, optional): The current path in the configuration. Defaults to "".

        Returns:
            dict: A dictionary containing the default hyperparameters.
        """
        hyperparameters = {}
        for key, value in config.items():
            # We cannot have encoded values in the key
            # Otherwise we need to store which is we have decoded en encode them once we need to go back to the dict.
            if isinstance(key, bytes):
                raise ValueError(f"Key {key!r} cannot be bytes, use string format")
            new_path = self._path_constructor(path, key)
            if key == self.HYPERPARAMETERS_KEY:
                # Extract only the default values
                hyperparameters[new_path] = self._extract_default_from_dict(value)
            elif isinstance(value, dict | DictConfig):
                hyperparameters.update(
                    self.get_default_hyperparameters(value, new_path)
                )
        return hyperparameters
