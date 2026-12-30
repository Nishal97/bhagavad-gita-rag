import gradio as gr 
import ollama

try:
    from .answering import MODEL, prepare
    from .datastore import ChromaVectorStore
    from .index_documents import ensure_index
except ImportError:
    from answering import MODEL, prepare
    from datastore import ChromaVectorStore
    from index_documents import ensure_index

store = ChromaVectorStore()
ensure_index(store)

def respond(question,history):
    past = []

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

        past.append({"role": turn["role"], "content": content})

    answer, msgs = prepare(store, question, past)
    if answer:
        yield answer
    if msgs is None:
        return

    stream = ollama.chat(
        model=MODEL,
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