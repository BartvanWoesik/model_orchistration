from functools import reduce
from typing import Callable, TypeVar

T = TypeVar("T")


class DataManipulator:
    """
    A class that represents a data manipulator.

    Attributes:
        pipeline_step (list[Callable[[T], T]]): A list of pipeline steps, where each step is a callable function that takes
            an input of type T and returns an output of type T.

    Methods:
        __init__(self, pipeline_steps: list[Callable[[T], T]]): Initializes a Manipulator object.
        composite_function(*func): A helper function to compose multiple functions.
        transform_data(self, data: T) -> T: Transforms the input data using the pipeline steps.

    """

    def __init__(self, pipeline_steps: list[Callable[[T], T]]):
        """
        Initializes a Manipulator object.

        Args:
            pipeline_steps (list[Callable[[T], T]]): A list of pipeline steps, where each step is a callable function that takes
                an input of type T and returns an output of type T.

        Returns:
            None
        """
        self.pipeline_step: list[Callable[[T], T]] = pipeline_steps
        self.pipeline = self._composite_function(self.pipeline_step)

    def _composite_function(self, *func):
        """
        Composes multiple functions into a single function.

        Args:
            *func: Variable number of functions to be composed.

        Returns:
            A function that represents the composition of the input functions.
        """
        # We need to reverse the order of the functions to get the correct order of execution
        func_tup = tuple(func[0][::-1])

        def compose(f, g):
            return lambda x: f(g(x))

        return reduce(compose, func_tup, lambda x: x)

    def transform_data(self, data: T) -> T:
        """
        Transforms the input data using the pipeline steps.

        Args:
            data (T): The input data to be transformed.

        Returns:
            T: The transformed data.
        """
        return self.pipeline(data)
