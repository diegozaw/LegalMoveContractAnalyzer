from openai import OpenAI

from config import OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)

response = client.responses.create(
    model="gpt-4.1-mini",
    input="Respondé únicamente con la palabra: OK"
)

print(response.output_text)