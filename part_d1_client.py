"""Part D1: client demos (errors, token cap, memory, rate limits)."""
import os

import mock_llm
from llm_client import STATS, LLMError, call_llm, call_llm_full, reset_stats
from report import Report

rep = Report(os.path.join("outputs", "reports", "part_d1.md"))


def main():
    """Run the four demos, resetting the mock before each."""
    hello = [{"role": "user", "content": "Hello"}]

    rep("### D1(a). Error handling")
    rep()
    mock_llm.reset()
    try:
        call_llm_full(hello, api_key=None)
    except LLMError as e:
        rep(f"- no Authorization header -> status {e.status_code} ({e})")
    mock_llm.reset()
    try:
        call_llm_full(hello, url=mock_llm.URL.replace("/completions", "/complete"))  # wrong path on purpose
    except LLMError as e:
        rep(f"- wrong URL -> status {e.status_code} ({e})")
    rep()

    rep("### D1(b). Token cap")
    rep()
    mock_llm.reset()
    r = call_llm_full([{"role": "system", "content": "You are helpful."}, {"role": "user", "content": "What can you do?"}], max_tokens=3)
    rep(f"- max_tokens=3 -> finish_reason '{r['finish_reason']}', truncated text: '{r['text']}'")
    rep()

    rep("### D1(c). The model has no memory")
    rep()
    mock_llm.reset()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    mock_llm.reset()
    with_history = call_llm([{"role": "user", "content": "My name is Asha."},
                             {"role": "assistant", "content": "Nice to meet you, Asha."},
                             {"role": "user", "content": "What is my name?"}])
    rep(f"- 'What is my name?' alone -> '{alone}'")
    rep(f"- same question after 'My name is Asha.' + an assistant reply in the same messages list -> '{with_history}'")
    rep()

    rep("### D1(d). Rate limits")
    rep()
    mock_llm.reset()
    reset_stats()
    ok = sum(1 for _ in range(30) if call_llm(hello))
    rep(f"- 30 calls in a loop: {ok} succeeded, {STATS['rate_limited']} rate-limited (429) responses, "
        f"{STATS['recovered']} recovered by retry, {mock_llm._state['calls']} calls to post in total")
    rep()
    rep.save()


if __name__ == "__main__":
    main()
