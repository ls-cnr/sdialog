"""Test Counsellor RAGAgentì"""

from sdialog import RAGAgent
from sdialog.personas import BasePersona


class Counsellor(BasePersona):
    """Counsellor universitario che aiuta gli studenti ad orientarsi nella scelta."""
    name: str = "Counsellor"

    def prompt(self) -> str:
        return """Sei un counsellor universitario.
Aiuti gli studenti a scegliere il corso di laurea più adatto.
Rispondi sempre in inglese."""
#Usa il tool search_knowledge_base per cercare informazioni sui corsi."""


def main():

    # Crea l'agente
    agent = RAGAgent(
        persona=Counsellor(),
        model="openai:llama3.1:8b",
        openai_api_base="http://localhost:11434/v1",
        retriever_url="http://localhost:7997",
        index_name="rag_chunks",
        docs_k=3
    )

    print(f"\nRAG Config: {agent.rag_info()}")

# Domande di test
    domande = [
        "Conosci la ricetta della pasta al pomodoro?",
        "Quali corsi di informatica sono disponibili?",
        "Quali università offrono corsi di ingegneria?",
#        "Cosa posso studiare in Sicilia?",
    ]

    for i, domanda in enumerate(domande, 1):
        print(f"\n Domanda {i}: {domanda}\n")
        print("-" * 40)

        try:
            risposta = agent(domanda)
            print(f"Risposta:\n{risposta}")
        except Exception as e:
            print(f"Errore: {e}")



    # Modalità interattiva
    print("\n Modalità interattiva (scrivi 'quit' per uscire)\n")
    while True:
        domanda = input("Studente: ").strip()
        if domanda.lower() in ['quit', 'exit', 'q']:
            break
        if not domanda:
            continue

        try:
            risposta = agent(domanda)
            print(f"\nCounsellor: {risposta}\n")
        except Exception as e:
            print(f"Errore: {e}\n")


if __name__ == "__main__":
    main()
