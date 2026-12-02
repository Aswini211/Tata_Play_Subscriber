"""Part D3: extract ticket fields with Pydantic validation and retries."""
import json
import os
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, lc_llm, reset_stats
from report import Report

MAX_RETRIES = 2
rep = Report(os.path.join("outputs", "reports", "part_d3.md"))


class TicketRecord(BaseModel):
    """Fields pulled out of one ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


SYSTEM = ("TICKET EXTRACTOR. You read one customer support ticket for a satellite TV provider and extract its fields. "
          "subscriber_id is the ID of the form TP followed by five digits, or null if the ticket has none; "
          "category is one of billing, signal, plan_change, cancellation, other; urgency is an integer from 1 (low) to 5 (critical); "
          "wants_refund is true only if the customer asks for money back.\n{format_instructions}")


def pydantic_demo():
    """Three quick Pydantic examples."""
    rep("### D3. Pydantic behaviour on hand-made inputs")
    rep()
    cases = [("urgency='3' (string)", {"category": "billing", "urgency": "3", "wants_refund": False}),
             ("urgency=9", {"category": "billing", "urgency": 9, "wants_refund": False}),
             ("category='refund'", {"category": "refund", "urgency": 2, "wants_refund": True})]
    for label, data in cases:
        try:
            rec = TicketRecord(**data)
            rep(f"- {label}: accepted, urgency = {rec.urgency!r} ({type(rec.urgency).__name__})")
        except ValidationError as e:
            errs = "; ".join(f"field '{'.'.join(map(str, er['loc']))}' -> {er['type']}" for er in e.errors())
            rep(f"- {label}: ValidationError: {errs}")
    rep()


def failure_kind(reply):
    """What kind of bad reply was this?"""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        return "not valid JSON: unreadable ticket" if reply.startswith("I am unable") else "not valid JSON: wrapped in chatty prose"
    try:
        TicketRecord(**data)
        return "other"
    except ValidationError as e:
        field = e.errors()[0]["loc"][0]
        return f"valid JSON, schema broken: {field} = {data.get(field)!r}"


def extract_all(tickets):
    """Extract every ticket, retrying with the validation error up to 2 times."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
        format_instructions=parser.get_format_instructions())
    chain = prompt | lc_llm | parser
    repair = lc_llm | parser  # retries send the full message history

    results, first_fail = [], Counter()
    for tid, text in zip(tickets["ticket_id"], tickets["text"]):
        history = prompt.invoke({"ticket": text}).to_messages()
        record, attempts = None, 0
        for attempt in range(MAX_RETRIES + 1):
            attempts = attempt + 1
            try:
                record = chain.invoke({"ticket": text}) if attempt == 0 else repair.invoke(history)
                break
            except OutputParserException as e:
                bad = e.llm_output if e.llm_output is not None else ""
                if attempt == 0:
                    first_fail[failure_kind(bad)] += 1
                history = history + [AIMessage(content=bad), HumanMessage(content=f"VALIDATION ERROR: {e}")]
        status = "valid" if record is not None else "manual_review"
        results.append({"ticket_id": tid, "status": status, "attempts": attempts,
                        "record": json.loads(record.model_dump_json()) if record else None})
    return results, first_fail


def main():
    """Run Part D3."""
    pydantic_demo()
    tickets = pd.read_csv("data/raw/tickets.csv", keep_default_na=False)
    mock_llm.reset()
    reset_stats()
    results, first_fail = extract_all(tickets)
    with open(os.path.join("outputs", "ticket_extractions.jsonl"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    rep("### D3. Extraction run over all 150 tickets")
    rep()
    outcome = Counter((r["status"], r["attempts"]) for r in results)
    rows = [{"outcome": "valid on first attempt", "tickets": outcome[("valid", 1)]},
            {"outcome": "valid after one retry", "tickets": outcome[("valid", 2)]},
            {"outcome": "valid after two retries", "tickets": outcome[("valid", 3)]},
            {"outcome": "manual_review", "tickets": sum(v for (s, _), v in outcome.items() if s == "manual_review")}]
    rep.table(pd.DataFrame(rows))
    rep(f"First-attempt failures: {sum(first_fail.values())}")
    rep()
    rep.table(pd.DataFrame(sorted(first_fail.items()), columns=["kind of first-attempt failure", "tickets"]))
    valid = [r["record"] for r in results if r["record"]]
    rep(f"Rate-limited responses recovered: {STATS['recovered']}; valid records: {len(valid)}, "
        f"wants_refund true: {sum(v['wants_refund'] for v in valid)}, null subscriber_id: {sum(v['subscriber_id'] is None for v in valid)}")
    rep()
    rep("manual_review tickets: " + ", ".join(r["ticket_id"] for r in results if r["status"] == "manual_review"))
    rep.save()


if __name__ == "__main__":
    main()
