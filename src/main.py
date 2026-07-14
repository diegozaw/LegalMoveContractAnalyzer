from image_parser import parse_contract_image
from agents.contextualization_agent import ContextualizationAgent
from agents.extraction_agent import ExtractionAgent


def main():

    print("=" * 50)
    print("LEGALMOVE CONTRACT ANALYZER")
    print("=" * 50)

    original = parse_contract_image(
        "data/test_contracts/contrato_original.png"
    )

    amendment = parse_contract_image(
        "data/test_contracts/adenda_simple.png"
    )

    context_agent = ContextualizationAgent()

    context = context_agent.run(
        original,
        amendment
    )

    print("\n===== CONTEXTO =====\n")
    print(context)

    extraction_agent = ExtractionAgent()

    result = extraction_agent.run(
        original,
        amendment,
        context
    )

    print("\n===== RESULTADO =====\n")

    print(result.model_dump_json(indent=4))


if __name__ == "__main__":
    main()