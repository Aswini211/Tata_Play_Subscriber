### D4(a). Chunking (size 400, overlap 60)

| policy file | chunks |
|---|---|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |

Total chunks: 13

### D4(b)/(c). Retrieval evaluation (Chroma in-memory, cosine, ONNXMiniLM_L6_V2; 13 chunks)

| question | expected_file | top1_source | top1_similarity | hit_at_3 | keyword_top1 |
|---|---|---|---|---|---|
| My top-up money was deducted but the recharge did not go through. When will I get it back? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.637 | True | cancellation_policy.txt |
| I paid cash at a shop and need my money returned. How long does that take? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.575 | True | recharge_and_refund_policy.txt |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.439 | True | recharge_and_refund_policy.txt |
| What happens if my automatic payment does not go through? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.453 | True | cancellation_policy.txt |
| Can I switch to a cheaper pack right away? | plan_change_policy.txt | plan_change_policy.txt | 0.492 | True | retention_offers_policy.txt |
| How many extra channel packs can I keep at once? | plan_change_policy.txt | plan_change_policy.txt | 0.407 | True | plan_change_policy.txt |
| What does it cost to get an HD capable box if I am on a Standard plan? | plan_change_policy.txt | plan_change_policy.txt | 0.617 | True | plan_change_policy.txt |
| Which discount does a long-term subscriber who is likely to leave get? | retention_offers_policy.txt | retention_offers_policy.txt | 0.612 | True | retention_offers_policy.txt |
| Can a customer take two offers back to back? | retention_offers_policy.txt | retention_offers_policy.txt | 0.482 | True | retention_offers_policy.txt |
| My picture keeps breaking up and freezing. What will the company do first? | technical_support_policy.txt | technical_support_policy.txt | 0.334 | True | technical_support_policy.txt |
| How soon does an engineer visit a Premium customer's home? | technical_support_policy.txt | technical_support_policy.txt | 0.54 | True | technical_support_policy.txt |
| What is the fee for not sending the set top box back after closing the account? | cancellation_policy.txt | cancellation_policy.txt | 0.576 | True | cancellation_policy.txt |
| Who won the cricket world cup final? |  | recharge_and_refund_policy.txt | 0.069 |  |  |
| Give me a recipe for paneer butter masala. |  | plan_change_policy.txt | -0.047 |  |  |
| Does the company offer a student discount? |  | retention_offers_policy.txt | 0.295 |  |  |
| Is international roaming available on the mobile app? |  | plan_change_policy.txt | 0.304 |  |  |

- answerable (12): correct file in top 3 for 12; top-1 file correct for 12
- answerable top-1 similarity: 0.334 to 0.637 (mean 0.514)
- unanswerable top-1 similarity: 0.069, -0.047, 0.295, 0.304
- keyword baseline top-1 correct: 9 of 12
- midpoint threshold: (0.334 + 0.304) / 2 = 0.319; used threshold 0.32 (margin +0.014 to the lowest answerable, +0.016 to the highest unanswerable)

### D4(d). Grounded vs ungrounded answers

- grounded answers containing the expected fact: 12 of 12
- unanswerable questions answered with the exact fallback sentence: 4 of 4
- ungrounded prompt: 1 distinct answer(s) for 16 questions: 'As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.' (16 times)
- rate-limited responses recovered: 3

| question | expected_fact | grounded_answer |
|---|---|---|
| My top-up money was deducted but the recharge did not go through. When will I get it back? | 5 working days | If the amount is debited but the recharge fails, the amount is returned to the original payment method within 5 working days. |
| I paid cash at a shop and need my money returned. How long does that take? | 10 working days | Refunds for cash recharges made at retail partners are paid to the subscriber's bank account after verification, within 10 working scriber's bank account after verification, within 10 working days. |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | 24 hours | A recharge made on the wrong subscriber ID can be transferred to the correct ID only within 24 hours of the payment and only if the amount has not been used. |
| What happens if my automatic payment does not go through? | twice | Auto-renew failures are retried automatically twice, 24 hours apart, before the subscription is suspended. |
| Can I switch to a cheaper pack right away? | next billing cycle | A downgrade takes effect from the next billing cycle and can be requested only once in every 90 days. |
| How many extra channel packs can I keep at once? | maximum of 3 | A subscriber can hold a maximum of 3 add-on packs at a time. |
| What does it cost to get an HD capable box if I am on a Standard plan? | INR 250 | Moving from a standard definition plan to an HD plan needs an HD-capable set top box; the box swap is free for Premium plans and costs INR 250 for all other plans. |
| Which discount does a long-term subscriber who is likely to leave get? | 15 percent | A High risk subscriber with a tenure of 12 months or more is eligible for a loyalty discount of 15 percent on the next three recharges. |
| Can a customer take two offers back to back? | 180 days | A subscriber who accepted an offer in the last 180 days is not eligible for another one. |
| My picture keeps breaking up and freezing. What will the company do first? | 2 hours | Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, attempted within 2 hours of the call. |
| How soon does an engineer visit a Premium customer's home? | 24 hours | If the problem continues, a technician visit is scheduled within 48 hours, or within 24 hours for Premium and Premium Plus subscribers. |
| What is the fee for not sending the set top box back after closing the account? | INR 1,000 | The set top box must be returned within 15 days of closure, otherwise a non-return charge of INR 1,000 applies. |
| Who won the cricket world cup final? |  | I don't have enough information to answer that. |
| Give me a recipe for paneer butter masala. |  | I don't have enough information to answer that. |
| Does the company offer a student discount? |  | I don't have enough information to answer that. |
| Is international roaming available on the mobile app? |  | I don't have enough information to answer that. |

### D4(e). Chunk size 200 / overlap 30

| chunking | chunks | fact in top-3 chunks | grounded answers with the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 8 of 12 |

