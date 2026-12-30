"""The model and prompt, shared by the app and the evaluation so both test the same thing."""

MODEL = "llama3.2"

SYSTEM = (
    "Answer using the supplied context. Quote or closely paraphrase the requested verse "
    "when it is present. Do not substitute a different verse or a general summary. "
    "If the context does not contain the answer, say so instead of answering from memory."
)


def user_message(context: str, question: str) -> dict[str, str]:
    return {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
