### D2. Ticket classification

146 readable tickets (4 unreadable '...' tickets dropped).

| prompt | valid labels | correct | accuracy | rate limits recovered |
|---|---|---|---|---|
| weak | 0 of 146 | 0 | 0.00% | 18 |
| zero_shot | 146 of 146 | 123 | 84.25% | 18 |
| few_shot | 146 of 146 | 142 | 97.26% | 18 |

Example weak-prompt output: 'This looks like a cancellation ticket because the customer mentions cancel.'

Tickets the few-shot prompt still gets wrong:

| ticket_id | text | true_category | few_shot |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

