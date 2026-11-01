# GPT-4o benchmark: PENDING

No OpenAI API key was available when this project was built (1 Nov 2026). No GPT-4o accuracy, latency or cost numbers
have been measured, and none are reported anywhere in this repo.

To produce them:
```bash
export OPENAI_API_KEY=sk-...
sodai benchmark --provider openai --out reports/benchmark_gpt4o.json
```
Then add the results next to the mock numbers in README.md and delete this file.
