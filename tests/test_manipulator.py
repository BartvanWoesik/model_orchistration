import pytest

from model_chassis.data_utils.manipulator import DataManipulator


@pytest.fixture
def pipeline_steps():
    return [lambda x: x + 1, lambda x: x * 2, lambda x: x - 3]


@pytest.fixture
def basic_manipulator(pipeline_steps):
    return DataManipulator(pipeline_steps)


# class TestDataManipulator:
#     def test_transform_data(self, basic_manipulator):
#         # Test transform_data method
#         assert basic_manipulator.transform_data(5) == 9
#         assert basic_manipulator.transform_data(10) == 19
#         assert basic_manipulator.transform_data(0) == -1

#     def test_transform_data_pandas(self, basic_manipulator):
#         # Test transform_data method with pandas DataFrame
#         df = pd.DataFrame({"A": [1, 2, 3]})
#         expected_result = pd.DataFrame({"A": [1, 3, 5]})
#         transformed_df = basic_manipulator.transform_data(df)
#         assert transformed_df.equals(expected_result)
