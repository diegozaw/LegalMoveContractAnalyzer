from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class ContextualizationAgent:

    def __init__(self):

        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0
        )

        self.system_prompt = """
Sos un analista legal senior.

Tu única responsabilidad es comprender la estructura de ambos documentos.

NO describas cambios.

Debés:

- identificar las secciones
- relacionar secciones equivalentes
- indicar si aparecen nuevas secciones
- indicar si alguna desaparece

Respondé en texto claro y estructurado.
"""

    def run(
        self,
        original_contract: str,
        amendment_contract: str,
    ) -> str:

        response = self.llm.invoke(
            [
                SystemMessage(content=self.system_prompt),
                HumanMessage(
                    content=f"""
CONTRATO ORIGINAL

{original_contract}


ADENDA

{amendment_contract}
"""
                )
            ]
        )

        return response.content