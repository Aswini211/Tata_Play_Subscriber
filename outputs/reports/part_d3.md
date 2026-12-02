### D3. Pydantic behaviour on hand-made inputs

- urgency='3' (string): accepted, urgency = 3 (int)
- urgency=9: ValidationError: field 'urgency' -> less_than_equal
- category='refund': ValidationError: field 'category' -> literal_error

### D3. Extraction run over all 150 tickets

| outcome | tickets |
|---|---|
| valid on first attempt | 118 |
| valid after one retry | 28 |
| valid after two retries | 0 |
| manual_review | 4 |

First-attempt failures: 32

| kind of first-attempt failure | tickets |
|---|---|
| not valid JSON: unreadable ticket | 4 |
| not valid JSON: wrapped in chatty prose | 12 |
| valid JSON, schema broken: category = 'Billing Issue' | 10 |
| valid JSON, schema broken: urgency = 7 | 6 |

Rate-limited responses recovered: 23; valid records: 146, wants_refund true: 31, null subscriber_id: 75

manual_review tickets: T0018, T0059, T0104, T0141
