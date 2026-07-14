import base64
from pathlib import Path

from openai import OpenAI

from config import OPENAI_API_KEY

client = OpenAI(
    api_key=OPENAI_API_KEY
)


def encode_image(image_path: str) -> str:
    """
    Convierte una imagen a Base64.
    """

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"No existe el archivo: {image_path}"
        )

    with path.open("rb") as image_file:
        return base64.b64encode(
            image_file.read()
        ).decode("utf-8")


def build_parser_prompt() -> str:
    """
    Prompt utilizado por GPT-4o Vision para extraer el texto del contrato.
    """

    return """
Sos un especialista en OCR de documentos legales.

Tu única tarea es transcribir el documento exactamente como aparece.

Reglas:

- Extraé TODO el texto.
- No resumas.
- No interpretes.
- No inventes información.
- Conservá títulos.
- Conservá subtítulos.
- Conservá numeración de cláusulas.
- Conservá el orden original.
- Si alguna palabra no puede leerse escribí [ILEGIBLE].

Respondé únicamente con el texto del documento.
"""

def build_request(base64_image: str):

    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": build_parser_prompt()
                },
                {
                    "type": "input_image",
                    "image_url": f"data:image/png;base64,{base64_image}"
                }
            ]
        }
    ]

def parse_contract_image(image_path: str) -> str:
    """
    Procesa una imagen de contrato utilizando GPT-4o Vision y
    devuelve el texto extraído.
    """

    base64_image = encode_image(image_path)

    try:
        response = client.responses.create(
            model="gpt-4o",
            input=build_request(base64_image)
        )

        return response.output_text

    except Exception as e:
        raise RuntimeError(
            f"Error al procesar la imagen con GPT-4o: {e}"
        )