from image_parser import parse_contract_image

texto = parse_contract_image(
    "data/test_contracts/adenda_simple.png"
)

print(texto)