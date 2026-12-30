import gradio as gr 
import ollama

try:
    from .datastore import ChromaVectorStore
    from .index_documents import ensure_index
    from .retrieval import get_context
except ImportError:
    from datastore import ChromaVectorStore
    from index_documents import ensure_index
    from retrieval import get_context

store = ChromaVectorStore()
ensure_index(store)

SYSTEM = (
    "Answer using the supplied context. Quote or closely paraphrase the requested verse "
    "when it is present. Do not substitute a different verse or a general summary. "
    "If the context does not contain the answer, say so instead of answering from memory."
)


def respond(question,history):
    context = get_context(store, question)

    msgs = [{"role":"system","content":SYSTEM}]

    for turn in history:
        content = turn["content"]

        if isinstance(content, list):
            content = "".join(
                block["text"]
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )

        msgs.append({"role": turn["role"], "content": content})

    msgs.append({
        "role": "user",
        "content": f"Context:\n{context}\n\nQuestion: {question}",
    })

    answer=""
    stream = ollama.chat(
        model="llama3.2",
        messages=msgs,
        stream=True,
    )
    for chunk in stream:
        answer += chunk.message.content
        yield answer

demo = gr.ChatInterface(
    respond,
    title="Bhagavad Gita Q&A",
    description="Ask a question and get an answer grounded in the text.",
    examples=["What is karma yoga?", "What does 2.47 say?", "How should I deal with failure?"],
)

demo.launch(
)