from copy import deepcopy
from functools import reduce, wraps
from typing import Callable, TypeVar

T = TypeVar("T")


def safe(fn):
    """
    A decorator that creates a safe version of the decorated function.
    The safe version of the function makes a deep copy of the arguments
    and keyword arguments before calling the original function.
    This ensures that the original arguments are not modified during the function call.

    Args:
        fn (function): The function to be decorated.

    Returns:
        function: The safe version of the decorated function.
    """

    @wraps(fn)
    def wrapper(self, *args, **kwargs):
        cp_args = deepcopy(args)
        cp_kwargs = deepcopy(kwargs)
        res = fn(self, *cp_args, **cp_kwargs)
        return res

    return wrapper


@DeprecationWarning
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

    @safe
    def transform_data(self, data: T) -> T:
        """
        Transforms the input data using the pipeline steps.

        Args:
            data (T): The input data to be transformed.

        Returns:
            T: The transformed data.
        """
        return self.pipeline(data)
