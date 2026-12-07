"""Part D (Tasks 1–4) — Client Verification, Ticket Classification, Extraction, and Policy RAG."""
import glob
import json
import os
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, call_llm, reset_stats


RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
ALLOWED_LABELS = {"billing", "signal", "plan_change", "cancellation"}


def get_embedding_function():
    """Return SentenceTransformerEmbeddingFunction if available, else Chroma's ONNXMiniLM_L6_V2."""
    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    except Exception:
        return embedding_functions.ONNXMiniLM_L6_V2()


def invoke_chat_prompt(prompt_value, max_tokens: int = 300) -> str:
    """Convert a LangChain ChatPromptValue into OpenAI-style messages and call call_llm."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    messages = [
        {"role": role_map[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]
    return call_llm(messages, temperature=0.0, max_tokens=max_tokens)


# ------------------------------------------------------------------ Task 1 Demos
def run_task1_demos() -> None:
    """Run the four client verification checks from Part D Task 1."""
    print("=== PART D TASK 1: CLIENT DEMOS ===")

    # (a) 401 missing Authorization and 404 wrong URL
    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], api_key="")
    except RuntimeError as exc:
        print("(a1) Missing auth error:", exc)

    mock_llm.reset()
    try:
        call_llm([{"role": "user", "content": "Hello"}], url="http://mock.local/v1/wrong")
    except RuntimeError as exc:
        print("(a2) Wrong URL error   :", exc)

    # (b) finish_reason == "length"
    mock_llm.reset()
    reset_stats()
    trunc_reply = call_llm([{"role": "user", "content": "Explain the refund policy."}], max_tokens=3)
    print(f"(b) max_tokens=3 reply={trunc_reply!r}, truncations={STATS['length_truncations']}")

    # (c) Stateless memory check
    mock_llm.reset()
    r1 = call_llm([{"role": "user", "content": "What is my name?"}])
    r2 = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Without history: {r1!r} | With history: {r2!r}")

    # (d) 30 calls triggering 3 rate limits -> 33 total post calls
    mock_llm.reset()
    reset_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(
        f"(d) 30 loop calls -> post_calls={STATS['post_calls']}, "
        f"recovered_429={STATS['rate_limit_retries']}"
    )


# ------------------------------------------------------------------ Task 2 Classifier
def run_task2_classifier() -> None:
    """Evaluate weak, strong zero-shot, and few-shot ticket classification prompts."""
    print("\n=== PART D TASK 2: TICKET CLASSIFIER ===")
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].copy()
    examples = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    strong_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support routing assistant. "
        "Classify the customer ticket into exactly one of the four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and nothing else. Do not create new labels."
    )

    weak_prompt = ChatPromptTemplate.from_messages([("system", weak_sys), ("human", "{text}")])
    zero_prompt = ChatPromptTemplate.from_messages([("system", strong_sys), ("human", "{text}")])

    few_msgs = [("system", strong_sys)]
    for _, row in examples.iterrows():
        few_msgs.append(HumanMessage(content=row["text"]))
        few_msgs.append(AIMessage(content=row["label"]))
    few_msgs.append(("human", "{text}"))
    few_prompt = ChatPromptTemplate.from_messages(few_msgs)

    results = {}
    for name, prompt in [("weak", weak_prompt), ("zero_shot", zero_prompt), ("few_shot", few_prompt)]:
        mock_llm.reset()
        reset_stats()
        chain = prompt | (lambda pv: invoke_chat_prompt(pv, max_tokens=30)) | StrOutputParser()
        preds = [chain.invoke({"text": t}).strip() for t in readable["text"]]
        results[name] = preds
        valid = sum(p in ALLOWED_LABELS for p in preds)
        correct = sum(p == y for p, y in zip(preds, readable["true_category"]))
        print(
            f"  {name:10s}: valid={valid}/146, correct={correct}/146 "
            f"({correct/146*100:.2f}%), recovered_429={STATS['rate_limit_retries']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"].values,
        "true_category": readable["true_category"].values,
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_df.to_csv(os.path.join(OUT_DIR, "ticket_classification.csv"), index=False)

    wrong = out_df[out_df["true_category"] != out_df["few_shot"]].merge(
        readable[["ticket_id", "text"]], on="ticket_id"
    )
    print("\nFour tickets misclassified by few-shot:")
    print(wrong.to_string(index=False))


# ------------------------------------------------------------------ Task 3 Extraction
class TicketRecord(BaseModel):
    """Structured extraction schema for support tickets."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_task3_extraction() -> None:
    """Demonstrate Pydantic validation and run structured extraction on all 150 tickets."""
    print("\n=== PART D TASK 3: STRUCTURED EXTRACTION ===")

    # 3 hand-made validation demos
    coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"Coerced urgency='3' -> {coerced.urgency!r} (type={type(coerced.urgency).__name__})")

    for label, bad_kwargs in [
        ("urgency=9", {"category": "billing", "urgency": 9, "wants_refund": False}),
        ("category='refund'", {"category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**bad_kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"ValidationError ({label}): field={err['loc']}, type={err['type']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR\n{format_instructions}"),
        ("human", "{text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    reset_stats()

    first_pass_valid = 0
    retry_valid = 0
    manual_review = 0
    non_json_failures = 0
    schema_failures = 0
    jsonl_lines = []
    valid_records = []

    for _, row in tickets.iterrows():
        pv = prompt.invoke({"text": row["text"]})
        role_map = {"system": "system", "human": "user", "ai": "assistant"}
        messages = [
            {"role": role_map[m.type], "content": m.content}
            for m in pv.to_messages()
        ]

        parsed_obj = None
        for attempt in range(1, 4):  # 1 initial + up to 2 retries
            raw_reply = call_llm(messages, temperature=0.0, max_tokens=200)
            try:
                parsed_obj = parser.invoke(raw_reply)
                if attempt == 1:
                    first_pass_valid += 1
                else:
                    retry_valid += 1
                break
            except (OutputParserException, ValidationError) as err:
                if attempt == 1:
                    try:
                        json.loads(raw_reply)
                        schema_failures += 1
                    except Exception:
                        non_json_failures += 1
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {err}"})

        if parsed_obj is not None:
            valid_records.append(parsed_obj)
            jsonl_lines.append(
                json.dumps({
                    "ticket_id": row["ticket_id"],
                    "status": "valid",
                    "attempts": attempt,
                    "record": json.loads(parsed_obj.model_dump_json()),
                })
            )
        else:
            manual_review += 1
            jsonl_lines.append(
                json.dumps({
                    "ticket_id": row["ticket_id"],
                    "status": "manual_review",
                    "attempts": 3,
                    "record": None,
                })
            )

    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(jsonl_lines) + "\n")

    refund_true = sum(r.wants_refund for r in valid_records)
    null_sid = sum(r.subscriber_id is None for r in valid_records)
    print(f"Outcomes: first_attempt={first_pass_valid}, after_retry={retry_valid}, manual_review={manual_review}")
    print(
        f"First-attempt failures ({non_json_failures + schema_failures}): "
        f"non_json={non_json_failures}, schema_violation={schema_failures}"
    )
    print(f"Recovered 429 rate limits: {STATS['rate_limit_retries']}")
    print(f"Valid record stats: wants_refund=True -> {refund_true}, null subscriber_id -> {null_sid}")


# ------------------------------------------------------------------ Task 4 Policy RAG
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character chunks without redundant trailing slivers."""
    chunks = []
    step = size - overlap
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    return chunks


def build_policy_collection(size: int = 400, overlap: int = 60, name: str = "policies"):
    """Create an in-memory ChromaDB cosine collection of policy chunks."""
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    ef = get_embedding_function()
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )

    ids, docs, metas = [], [], []
    counts_by_file = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        chunks = chunk_text(content, size=size, overlap=overlap)
        counts_by_file[fname] = len(chunks)
        for idx, ch in enumerate(chunks):
            ids.append(f"{fname}::chunk_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, counts_by_file


def retrieve(collection, query: str, k: int = 3) -> list[dict]:
    """Retrieve top-k chunks with cosine similarity (1 - cosine_distance)."""
    res = collection.query(query_texts=[query], n_results=k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "source": meta["source"],
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return hits


def run_task4_rag() -> None:
    """Run policy chunking, retrieval evaluation, threshold calibration, and chunk-size experiment."""
    print("\n=== PART D TASK 4: POLICY RAG ASSISTANT ===")
    col_400, counts_400 = build_policy_collection(size=400, overlap=60, name="policies_400")
    print(f"Chunks (400/60): total={sum(counts_400.values())}, per_file={counts_400}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")

    # Policy texts for keyword baseline
    policy_texts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            words = set(re.findall(r"[a-z]+", f.read().lower())) - set(mock_llm.STOP)
            policy_texts[fname] = words

    threshold = 0.32
    fallback_msg = "I don't have enough information to answer that."
    grounded_sys = (
        "POLICY ASSISTANT. Answer the question using only the context below. "
        f"If the context does not contain the answer, respond with exactly: {fallback_msg}"
    )
    ungrounded_sys = "POLICY ASSISTANT. Answer the question."

    ans_top1_sims, unans_top1_sims = [], []
    top1_hits, top3_hits, kw_hits = 0, 0, 0
    rag_rows = []

    mock_llm.reset()
    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        exp_fact = row["expected_fact"]

        hits = retrieve(col_400, q, k=3)
        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit3 = int(exp_file in [h["source"] for h in hits]) if exp_file else 0

        # Keyword baseline
        q_words = set(re.findall(r"[a-z]+", q.lower())) - set(mock_llm.STOP)
        kw_best = max(sorted(policy_texts.keys()), key=lambda fn: len(q_words & policy_texts[fn]))

        if exp_file:
            ans_top1_sims.append(top1_sim)
            top1_hits += int(top1_src == exp_file)
            top3_hits += hit3
            kw_hits += int(kw_best == exp_file)
        else:
            unans_top1_sims.append(top1_sim)

        # Grounded answer
        if top1_sim < threshold:
            grounded_ans = fallback_msg
        else:
            ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
            user_msg = f"CONTEXT:\n{ctx_block}\n\nQUESTION:\n{q}"
            grounded_ans = call_llm(
                [{"role": "system", "content": grounded_sys}, {"role": "user", "content": user_msg}],
                temperature=0.0,
                max_tokens=200,
            )

        # Ungrounded answer
        ungrounded_ans = call_llm(
            [{"role": "system", "content": ungrounded_sys}, {"role": "user", "content": q}],
            temperature=0.0,
            max_tokens=200,
        )

        rag_rows.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": top1_src,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": hit3,
            "grounded_answer": grounded_ans,
            "ungrounded_answer": ungrounded_ans,
        })

    rag_df = pd.DataFrame(rag_rows)
    rag_df.to_csv(os.path.join(OUT_DIR, "rag_eval.csv"), index=False)

    print(f"Retrieval (12 answerable): top-1={top1_hits}/12, top-3={top3_hits}/12, keyword_top1={kw_hits}/12")
    print(
        f"Answerable top-1 sim  : min={min(ans_top1_sims):.3f}, max={max(ans_top1_sims):.3f}, "
        f"mean={sum(ans_top1_sims)/len(ans_top1_sims):.3f}"
    )
    print("Unanswerable top-1 sim:", [round(s, 3) for s in unans_top1_sims])

    ans_rows = rag_df[rag_df["expected_file"] != ""].merge(eval_df[["question", "expected_fact"]], on="question")
    grounded_fact_hits = sum(
        r["expected_fact"].lower() in r["grounded_answer"].lower() for _, r in ans_rows.iterrows()
    )
    unans_fallbacks = sum(
        r["grounded_answer"].strip() == fallback_msg
        for _, r in rag_df[rag_df["expected_file"] == ""].iterrows()
    )
    print(f"Grounded facts present: {grounded_fact_hits}/12 | Unanswerable fallbacks: {unans_fallbacks}/4")

    # Task 4(e): Smaller chunk size comparison (size=200, overlap=30)
    col_200, counts_200 = build_policy_collection(size=200, overlap=30, name="policies_200")
    mock_llm.reset()
    top3_fact_200, ans_fact_200 = 0, 0
    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"].lower()
        hits = retrieve(col_200, q, k=3)
        ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        if exp_fact in ctx_block.lower():
            top3_fact_200 += 1
        if hits[0]["similarity"] >= threshold:
            user_msg = f"CONTEXT:\n{ctx_block}\n\nQUESTION:\n{q}"
            ans = call_llm(
                [{"role": "system", "content": grounded_sys}, {"role": "user", "content": user_msg}],
                temperature=0.0,
                max_tokens=200,
            )
            if exp_fact in ans.lower():
                ans_fact_200 += 1

    print(
        f"Chunks (200/30): total={sum(counts_200.values())}, "
        f"fact_in_top3={top3_fact_200}/12, grounded_answer_fact={ans_fact_200}/12"
    )


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    run_task1_demos()
    run_task2_classifier()
    run_task3_extraction()
    run_task4_rag()


if __name__ == "__main__":
    main()
