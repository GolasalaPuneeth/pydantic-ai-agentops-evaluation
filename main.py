from pydantic_ai import Agent, RunContext
from dotenv import load_dotenv
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import EqualsExpected, EvaluatorContext

# test case with groq
load_dotenv()

roulette_agent = Agent(
    'groq:openai/gpt-oss-120b',
    deps_type=int,
    output_type=bool,
    instructions=(
        'Use the `roulette_wheel` function to see if the '
        'customer has won based on the number they provide.'
    ),
)

@roulette_agent.tool
async def roulette_wheel(ctx: RunContext[int], square: int) -> str:
    """check if the square is a winner"""
    return 'winner' if square == ctx.deps else 'loser'


def run_roulette_case(inputs: dict[str, str | int]) -> bool:
    """Run one evaluation case through the agent."""
    prompt = str(inputs['prompt'])
    winning_number = int(inputs['winning_number'])
    result = roulette_agent.run_sync(prompt, deps=winning_number)
    return result.output


def output_is_boolean(ctx: EvaluatorContext) -> bool:
    """Custom evaluator: demonstrate an evaluator that inspects the full context."""
    return isinstance(ctx.output, bool)


roulette_dataset = Dataset(
    name='roulette-agent',
    cases=[
        Case(
            name='number eighteen wins',
            inputs={
                'prompt': 'Put my money on square eighteen',
                'winning_number': 18,
            },
            expected_output=True,
        ),
        Case(
            name='number five loses',
            inputs={
                'prompt': 'I bet five is the winner',
                'winning_number': 18,
            },
            expected_output=False,
        ),
        Case(
            name='number seven wins',
            inputs={
                'prompt': 'Put my money on square seven',
                'winning_number': 7,
            },
            expected_output=True,
        ),
    ],
    evaluators=[EqualsExpected(), output_is_boolean],
)


if __name__ == '__main__':
    report = roulette_dataset.evaluate_sync(
        run_roulette_case,
        name='roulette learning experiment',
        progress=True,
    )
    report.print()