# Paws & Co. Tool-Calling Assistant

Elizabeth Cordova – Competency 6

A local assistant for a fictional pet supply shop. A local AI model answers questions and can ask to use three approved Python tools. My code checks every tool request before running it.

## Model

- **qwen3:4b** through Ollama (version 0.40.22)
- Python package: `ollama`

## How to run it

1. Install Ollama from ollama.com, then run `ollama pull qwen3:4b`
2. `py -m venv .venv`
3. `.venv\Scripts\python -m pip install -r requirements.txt`
4. Run all tests: `.venv\Scripts\python app.py`
5. Or ask one question: `.venv\Scripts\python app.py "Is the Chew Rope Toy in stock?"`

## The tools

| Tool | What it does |
|---|---|
| `lookup_product` | Reads `products.json` (fictional products) and returns price, stock, and weight |
| `calculate_order_total` | Price x quantity with an optional discount (in cents, quote only) |
| `convert_weight` | Converts between lb, kg, and oz |

## How it works

1. The question and tool descriptions are sent to the model.
2. If the model needs a tool, it sends a structured `tool_calls` request (not plain text).
3. My code **checks the request**: the tool must be on the approved list, all required arguments must be there, no extra arguments, correct types (no text where a number should be), and values in the allowed range.
4. If it passes, the tool runs and the result goes back to the model.
5. The model writes the final answer using the tool result.
6. Everything is saved in `logs/interaction_log.jsonl`.

## Test results

See `example_run.txt` for the full output.

| Question | Tool used | Result |
|---|---|---|
| Senior Dog Formula price and stock | lookup_product | $39.99, 7 in stock |
| 3 Puppy Kibble with 10% off | lookup_product, then calculate_order_total | $67.47 |
| 30 lb in kg | convert_weight | 13.61 kg |
| Good puppy name | none | "Buddy" |
| Reflective Leash in stock? | lookup_product | Out of stock |
| Catnip Mouse price | none | Not in our catalog |

I also sent 5 bad requests straight to the validator. All were blocked: an unknown tool, a quantity written as text, a quantity of 50 (limit is 20), an extra argument (`run_code`), and a unit that isn't allowed ("stones").

## Risks this prevents

- **Running unknown functions:** only the 3 approved tools can run, so a request like `delete_all_products` is blocked.
- **Bad or sneaky arguments:** extra arguments (like `run_code`) and wrong types are rejected before reaching my code.
- **Unrealistic orders:** quantities and discounts must be in a set range.
- **Crashes:** if a tool fails, the error goes back to the model instead of crashing the app.
- **Endless loops:** the model can only call tools 5 times per question.

## Surprising behavior

- Even with thinking turned off, qwen3 sometimes wrote its reasoning into the answer. I added code to remove anything before `</think>` so customers only see the final answer.
- For the Catnip Mouse, the model didn't call the tool at all. It read the allowed product list in the tool description and answered on its own.
- It was slow on my laptop (about 1 to 2 minutes per tool question).

## AI Assistance
I used Claude to assist with code validation, folder organization, used it to help organize the README folder to make sure all crietera is inlcuded. 