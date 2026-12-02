### D1(a). Error handling

- no Authorization header -> status 401 (HTTP 401: missing or invalid API key: Missing or invalid Authorization header)
- wrong URL -> status 404 (HTTP 404: wrong endpoint URL: Not Found)

### D1(b). Token cap

- max_tokens=3 -> finish_reason 'length', truncated text: 'I am'

### D1(c). The model has no memory

- 'What is my name?' alone -> 'I do not know your name.'
- same question after 'My name is Asha.' + an assistant reply in the same messages list -> 'Your name is Asha.'

### D1(d). Rate limits

- 30 calls in a loop: 30 succeeded, 3 rate-limited (429) responses, 3 recovered by retry, 33 calls to post in total

