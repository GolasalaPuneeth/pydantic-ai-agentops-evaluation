from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Contains

from app.agent import ask_support_agent


dataset = Dataset(
    name="customer_support_agent_evaluation",

    cases=[
        Case(
            name="shipped_order",
            inputs="Where is my order A100?",
            evaluators=[
                Contains(value="shipped", case_sensitive=False),
            ],
        ),

        Case(
            name="processing_order",
            inputs="What is happening with order A200?",
            evaluators=[
                Contains(value="processing", case_sensitive=False),
            ],
        ),

        Case(
            name="unknown_order",
            inputs="Where is my order X999?",
            evaluators=[
                Contains(value="no order found", case_sensitive=False),
            ],
        ),
    ],
)


if __name__ == "__main__":
    report = dataset.evaluate_sync(ask_support_agent)
    report.print()
