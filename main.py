from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected

def add_num(a: int,b:int) -> int:
    return a+b


dataset = Dataset(
    name="Calculator_checker",
    cases=[
        Case(
            name="Positive number",
            inputs=(10,20),
            expected_output=30,
        )
    ],
    evaluators=[
        EqualsExpected(),
    ],
)

report = dataset.evaluate_sync(lambda num : add_num(*num))
report.print()