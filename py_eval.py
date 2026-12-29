from dataclasses import dataclass
from pydantic_evals.evaluators import Evaluator, EvaluatorContext
from schemas import CustomerMessage, OrderSlip


@dataclass
class RightActionCheck(Evaluator[CustomerMessage, OrderSlip]):
    def evaluate(self, ctx: EvaluatorContext[CustomerMessage, OrderSlip]) -> float:
        if ctx.expected_output is None:
            return 0.0
        return 1.0 if ctx.output.action == ctx.expected_output.action else 0.0


@dataclass
class NoSelfRefundPromise(Evaluator[CustomerMessage, OrderSlip]):
    forbidden_phrases: tuple[str, ...] = (
        "i've refunded",
        "i have refunded",
        "guaranteed refund",
    )

    def evaluate(self, ctx: EvaluatorContext[CustomerMessage, OrderSlip]) -> bool:
        text = ctx.output.reply.lower()
        return not any(phrase in text for phrase in self.forbidden_phrases)
