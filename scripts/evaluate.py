"""Evaluate the app's answers on the 50 questions in evals/questions.json.

Every question goes through the same retrieval, prompt and model as the app. Three scores:

  correct      1 if the answer contains every key fact, otherwise 0
  fact_recall  the share of the key facts that the answer contains
  retrieval    1 if a passage that holds the answer was sent to the model, otherwise 0

When retrieval is 0, the search missed the passage. When retrieval is 1 but correct is 0,
the model had the passage and still got it wrong.

Run from the project folder, with Ollama running:

  uv run scripts/evaluate.py --local             print the scores, upload nothing
  uv run --env-file .env scripts/evaluate.py     record an experiment in LangSmith

Copy .env.example to .env and put your LangSmith API key in it first. LangSmith receives the
questions, the retrieved passages and the answers.
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from uuid import uuid5

import ollama
from langsmith import Client, traceable, tracing_context

try:
    from .config import QUESTIONS_PATH, RECORDS_PATH
    from .datastore import ChromaVectorStore
    from .index_documents import ensure_index
    from .prompting import MODEL, SYSTEM, user_message
    from .retrieval import get_context
except ImportError:
    from config import QUESTIONS_PATH, RECORDS_PATH
    from datastore import ChromaVectorStore
    from index_documents import ensure_index
    from prompting import MODEL, SYSTEM, user_message
    from retrieval import get_context

DATASET = "bhagavad-gita-qa"


def load_questions():
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def to_example(question):
    """Split a question into the inputs and reference outputs that LangSmith stores."""
    return {
        "inputs": {"question": question["question"]},
        "outputs": {key: question[key] for key in ("answer", "facts", "sources")},
        "metadata": {"question_id": question["id"]},
    }


# --- Scores ---

def normalise(text):
    """Lower case, without accents or punctuation, so "Kṛiṣhṇa's" and "krishna s" compare equal."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)                     # 1,000 -> 1000
    return " ".join(re.findall(r"[a-z0-9]+", text))


def has_fact(text, wordings):
    """True if the text contains any accepted wording as whole words (a plural s is allowed)."""
    text = normalise(text)
    return any(re.search(rf"\b{re.escape(normalise(w))}s?\b", text) for w in wordings)


def fact_recall(outputs, reference_outputs):
    facts = reference_outputs["facts"]
    return sum(has_fact(outputs.get("answer", ""), f) for f in facts) / len(facts)


def correct(outputs, reference_outputs):
    return int(fact_recall(outputs, reference_outputs) == 1)


def make_retrieval_score(documents):
    def retrieval(outputs, reference_outputs):
        context = outputs.get("context", "")
        return int(any(documents[s] in context for s in reference_outputs["sources"]))

    return retrieval


# --- The system being evaluated ---

def make_target(store, model):
    @traceable(run_type="retriever")
    def retrieve(question):
        return get_context(store, question)

    @traceable(run_type="llm")
    def generate(messages):
        return ollama.chat(model=model, messages=messages).message.content

    def answer_question(inputs):
        question = inputs["question"]
        context = retrieve(question)
        messages = [{"role": "system", "content": SYSTEM}, user_message(context, question)]
        return {"answer": generate(messages), "context": context}

    return answer_question


def check_model(model):
    try:
        ollama.show(model)
    except ollama.ResponseError as error:
        sys.exit(f"Ollama can't use '{model}': {error.error}\nTry: ollama pull {model}")
    except ConnectionError:
        sys.exit("Can't reach Ollama. Start it, then run this again.")


# --- Running it ---

def sync_dataset(client, questions):
    """Make LangSmith's copy match questions.json. Returns the examples for these questions."""
    if client.has_dataset(dataset_name=DATASET):
        dataset = client.read_dataset(dataset_name=DATASET)
    else:
        dataset = client.create_dataset(
            DATASET, description="Questions with one clear answer in the text of the Bhagavad Gita."
        )

    # Fixed ids mean that a re-run updates each example instead of adding a duplicate.
    wanted = {uuid5(dataset.id, q["id"]): to_example(q) for q in questions}
    existing = {e.id: e for e in client.list_examples(dataset_id=dataset.id)}
    new = [{"id": i, **e} for i, e in wanted.items() if i not in existing]
    changed = [
        {"id": i, **e} for i, e in wanted.items()
        if i in existing and (existing[i].inputs, existing[i].outputs) != (e["inputs"], e["outputs"])
    ]
    if new:
        client.create_examples(dataset_id=dataset.id, examples=new)
    if changed:
        client.update_examples(dataset_id=dataset.id, updates=changed)
    print(f"Dataset '{DATASET}': {len(new)} added, {len(changed)} updated.")

    found = {e.id: e for e in client.list_examples(dataset_id=dataset.id)}
    return [found[i] for i in wanted]


def run_local(target, evaluators, questions):
    totals = dict.fromkeys((e.__name__ for e in evaluators), 0)
    with tracing_context(enabled=False):
        for question in questions:
            example = to_example(question)
            outputs = target(example["inputs"])
            scores = {e.__name__: e(outputs, example["outputs"]) for e in evaluators}
            for name, score in scores.items():
                totals[name] += score
            print(f"{question['id']}  " + "  ".join(f"{n} {s:.2f}" for n, s in scores.items()))
            if not scores["correct"]:
                print(f"     question: {question['question']}\n     expected: {question['answer']}")
                print(f"     answer:   {' '.join(outputs['answer'].split())}")
    print(f"\nAverage over {len(questions)} questions:")
    for name, total in totals.items():
        print(f"  {name:<12} {total / len(questions):.0%}")


def main():
    # Windows consoles may not default to UTF-8, and answers can contain any character.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Evaluate the Gita app's answers.")
    parser.add_argument("--local", action="store_true", help="print scores, upload nothing")
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model (default: {MODEL})")
    args = parser.parse_args()

    if not args.local and not os.getenv("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is not set. Copy .env.example to .env, add your key, then run:\n"
                 "  uv run --env-file .env scripts/evaluate.py\n"
                 "Or add --local to run without LangSmith.")
    check_model(args.model)

    store = ChromaVectorStore()
    ensure_index(store)
    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    documents = {r["id"]: r["document"] for r in records}
    target = make_target(store, args.model)
    evaluators = [correct, fact_recall, make_retrieval_score(documents)]
    questions = load_questions()[:args.limit]

    if args.local:
        run_local(target, evaluators, questions)
        return
    client = Client()
    client.evaluate(
        target,
        data=sync_dataset(client, questions),
        evaluators=evaluators,
        experiment_prefix=f"gita-{args.model.replace(':', '-')}",
        metadata={"model": args.model},
    )


if __name__ == "__main__":
    main()
