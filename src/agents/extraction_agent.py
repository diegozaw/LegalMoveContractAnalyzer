from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from models import ContractChangeOutput


class ExtractionAgent:

    def __init__(self):

        llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0
        )

        self.llm = llm.with_structured_output(
            ContractChangeOutput
        )

        self.system_prompt = """
Sos un auditor legal.

Identificá únicamente los cambios introducidos por la adenda.

Detectá:

- modificaciones
- agregados
- eliminaciones

No inventes información.
"""

    def run(
        self,
        original_contract: str,
        amendment_contract: str,
        context_map: str,
    ) -> ContractChangeOutput:

        return self.llm.invoke(
            [
                SystemMessage(content=self.system_prompt),
                HumanMessage(
                    content=f"""
MAPA CONTEXTUAL

{context_map}


CONTRATO ORIGINAL

{original_contract}


ADENDA

{amendment_contract}
"""
                )
            ]
        )