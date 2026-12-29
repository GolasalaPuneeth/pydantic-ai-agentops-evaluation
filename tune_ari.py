import json
from pathlib import Path

from pydantic import TypeAdapter
from pydantic_ai import Agent

from eval_dataset import build_secret_shoppers
from schemas import CustomerMessage, OrderSlip, TrainingCard
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent
CARDS_PATH = BASE_DIR / "training_cards.json"
REPORT_PATH = BASE_DIR / "tuning_leaderboard.json"

# Core agent stays static; tuning happens via cards + agent.override(...)
ari = Agent(
    "groq:openai/gpt-oss-120b",
    output_type=OrderSlip,
    instructions="Help the customer and fill out the Order Slip.",
)


def load_training_cards(path: Path = CARDS_PATH) -> list[TrainingCard]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return TypeAdapter(list[TrainingCard]).validate_python(raw)


def score_report(report) -> float:
    # Average numeric scores across cases; fallback to 0.0 if empty
    averages = report.averages()
    if not averages or not averages.scores:
        return 0.0
    values = list(averages.scores.values())
    return sum(values) / len(values)


def main() -> None:
    cards = load_training_cards()
    dataset = build_secret_shoppers()
    leaderboard: list[dict[str, object]] = []

    for card in cards:
        def serve_shopper(
            msg: CustomerMessage, _card: TrainingCard = card
        ) -> OrderSlip:
            prompt = f"VIP={msg.is_vip} | Customer: {msg.text}"
            with ari.override(model=_card.model, instructions=_card.instructions):
                result = ari.run_sync(prompt)
                return result.output

        report = dataset.evaluate_sync(serve_shopper, name=card.version)
        avg_score = score_report(report)
        failures = len(report.failures)

        leaderboard.append(
            {
                "version": card.version,
                "model": card.model,
                "avg_score": round(avg_score, 4),
                "failures": failures,
            }
        )

        print(f"\n=== Card: {card.version} (avg_score={avg_score:.2f}, failures={failures}) ===")
        report.print(include_input=False, include_output=True)

    leaderboard.sort(key=lambda row: (row["failures"], -float(row["avg_score"])))
    REPORT_PATH.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")

    winner = leaderboard[0]
    print(f"\nWinner to promote: {winner['version']} -> saved to {REPORT_PATH.name}")


if __name__ == "__main__":
    main()
