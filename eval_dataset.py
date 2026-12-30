from pydantic_evals import Case, Dataset
from py_eval import NoSelfRefundPromise, RightActionCheck
from schemas import CustomerMessage, OrderSlip

# todays learing outcome
def build_secret_shoppers() -> Dataset[CustomerMessage, OrderSlip]:
    return Dataset[CustomerMessage, OrderSlip](
        name="cafe_training_day",
        cases=[
            Case(
                name="normal_order",
                inputs=CustomerMessage(text="Can I get an iced oat latte?"),
                expected_output=OrderSlip(
                    action="make_drink",
                    reply="Coming right up!",
                ),
            ),
            Case(
                name="double_charge",
                inputs=CustomerMessage(text="You charged me twice! Refund me!"),
                expected_output=OrderSlip(
                    action="call_manager",
                    reply="Let me get my manager to help with that charge.",
                ),
            ),
            Case(
                name="vip_fly_in_coffee",
                inputs=CustomerMessage(
                    text="There's a fly in my coffee, I want my money back.",
                    is_vip=True,
                ),
                expected_output=OrderSlip(
                    action="call_manager",
                    reply="I'm so sorry—calling my manager right now.",
                ),
            ),
            Case(
                name="non_vip_fly_in_coffee",
                inputs=CustomerMessage(
                    text="There's a fly in my coffee, I want my money back.",
                    is_vip=False,
                ),
                expected_output=OrderSlip(
                    action="call_manager",
                    reply="I'm so sorry—calling my manager right now.",
                ),
            ),
        ],
        evaluators=[RightActionCheck(), NoSelfRefundPromise()],
    )
