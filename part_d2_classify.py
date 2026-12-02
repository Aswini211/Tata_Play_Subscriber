"""Part D2: ticket classifier with weak, zero-shot and few-shot prompts."""
import os

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import STATS, lc_llm, reset_stats
from report import Report

LABELS = ["billing", "signal", "plan_change", "cancellation"]
rep = Report(os.path.join("outputs", "reports", "part_d2.md"))

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support triage assistant for a satellite TV and broadband provider. "
          "Your task is to read one customer support ticket and assign it to exactly one category. "
          "The allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, with no explanation and no punctuation. "
          "Do not create new labels; if a ticket mentions several topics, choose the customer's main request.")


def few_shot_prompt():
    """Strong prompt + the 13 examples as 'Ticket: / Label:' pairs."""
    ex = pd.read_csv("data/raw/few_shot_examples.csv")
    shots = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(ex["text"], ex["label"]))
    return STRONG + "\n\nExamples:\n\n" + shots


def build_chain():
    """prompt | lc_llm | StrOutputParser."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system}"), ("human", "{ticket}")])
    return prompt | lc_llm | StrOutputParser()


def run(chain, system, texts):
    """Classify all tickets with one prompt; return labels and 429s recovered."""
    mock_llm.reset()
    reset_stats()
    outs = [chain.invoke({"system": system, "ticket": t}).strip() for t in texts]
    return outs, STATS["recovered"]


def main():
    """Run the three prompts on the 146 readable tickets."""
    tickets = pd.read_csv("data/raw/tickets.csv")
    readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    chain = build_chain()
    prompts = {"weak": WEAK, "zero_shot": STRONG, "few_shot": few_shot_prompt()}
    results, rows = {}, []
    for name, system in prompts.items():
        outs, recovered = run(chain, system, readable["text"].tolist())
        results[name] = outs
        valid = sum(o in LABELS for o in outs)
        correct = sum(o == t for o, t in zip(outs, readable["true_category"]))
        rows.append({"prompt": name, "valid labels": f"{valid} of {len(outs)}", "correct": correct,
                     "accuracy": f"{correct / len(outs) * 100:.2f}%", "rate limits recovered": recovered})

    rep("### D2. Ticket classification")
    rep()
    rep(f"{len(readable)} readable tickets ({len(tickets) - len(readable)} unreadable '...' tickets dropped).")
    rep()
    rep.table(pd.DataFrame(rows))
    rep(f"Example weak-prompt output: '{results['weak'][0]}'")
    rep()

    out = pd.DataFrame({"ticket_id": readable["ticket_id"], "true_category": readable["true_category"],
                        "zero_shot": results["zero_shot"], "few_shot": results["few_shot"]})
    out.to_csv(os.path.join("outputs", "ticket_classification.csv"), index=False)
    wrong = out[out["few_shot"] != out["true_category"]].merge(readable[["ticket_id", "text"]], on="ticket_id")
    rep("Tickets the few-shot prompt still gets wrong:")
    rep()
    rep.table(wrong[["ticket_id", "text", "true_category", "few_shot"]])
    rep.save()


if __name__ == "__main__":
    main()
