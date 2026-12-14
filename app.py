import json
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
import ollama

MODEL = "qwen3:4b"
BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "products.json"
LOG_FILE = BASE_DIR / "logs" / "interaction_log.jsonl"
MAX_ROUNDS = 5  # stops the model from calling tools forever

SYSTEM_PROMPT = (
    "You are a helpful assistant for Paws & Co., a small pet supply shop. "
    "Use the tools for product information, order totals, and weight conversions. "
    "Answer general questions yourself without tools. Keep answers short and friendly."
)


#TOOLS
def load_products():
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


PRODUCT_NAMES = [p["name"] for p in load_products()]
UNITS = ["lb", "kg", "oz"]


def lookup_product(product_name):
    """Find a product in products.json. Returns a copy so the original record isn't changed."""
    for product in load_products():
        if product["name"] == product_name:
            return dict(product)
    raise LookupError(f"No product named '{product_name}'")


def calculate_order_total(unit_price_cents, quantity, discount_percent=0):
    """Quote only: price x quantity minus a percent discount, in whole cents.
    It does not check stock or reserve anything."""
    subtotal = unit_price_cents * quantity
    discount = round(subtotal * discount_percent / 100)
    total = subtotal - discount
    return {
        "subtotal_cents": subtotal,
        "discount_cents": discount,
        "total_cents": total,
        "total_dollars": f"${total / 100:.2f}",
    }


POUNDS_PER_UNIT = {"lb": 1.0, "kg": 2.20462, "oz": 1 / 16}

def convert_weight(value, from_unit, to_unit):
    """Convert between pounds (lb), kilograms (kg), and ounces (oz)."""
    pounds = value * POUNDS_PER_UNIT[from_unit]
    result = pounds / POUNDS_PER_UNIT[to_unit]
    return {"value": value, "from_unit": from_unit, "result": round(result, 2), "to_unit": to_unit}

##APPROVED TOOL LIST 
# Only these tools can run. Each argument lists its type, whether it's required,
# and its allowed values (a list) or allowed range (min, max).

TOOLS = {
    "lookup_product": {
        "function": lookup_product,
        "params": {
            "product_name": {"type": "string", "required": True, "allowed": PRODUCT_NAMES},
        },
    },
    "calculate_order_total": {
        "function": calculate_order_total,
        "params": {
            "unit_price_cents": {"type": "integer", "required": True, "min": 1, "max": 100000},
            "quantity": {"type": "integer", "required": True, "min": 1, "max": 20},
            "discount_percent": {"type": "integer", "required": False, "min": 0, "max": 100},
        },
    },
    "convert_weight": {
        "function": convert_weight,
        "params": {
            "value": {"type": "number", "required": True, "min": 0, "max": 1000},
            "from_unit": {"type": "string", "required": True, "allowed": UNITS},
            "to_unit": {"type": "string", "required": True, "allowed": UNITS},
        },
    },
}

# Descriptions the model reads to decide which tool to use
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_product",
            "description": "Look up a Paws & Co. product's category, price in cents, units in stock, and weight in pounds. Does not reserve anything.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {"type": "string", "enum": PRODUCT_NAMES},
                },
                "required": ["product_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_order_total",
            "description": "Quote an order total in cents from a unit price in cents and a quantity, with an optional whole-number percent discount. A quote does not check stock or reserve items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "unit_price_cents": {"type": "integer", "minimum": 1, "maximum": 100000,
                                         "description": "Price of one item in cents, e.g. 2499 for $24.99"},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
                    "discount_percent": {"type": "integer", "minimum": 0, "maximum": 100},
                },
                "required": ["unit_price_cents", "quantity"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_weight",
            "description": "Convert a weight between pounds (lb), kilograms (kg), and ounces (oz).",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number", "minimum": 0, "maximum": 1000},
                    "from_unit": {"type": "string", "enum": UNITS},
                    "to_unit": {"type": "string", "enum": UNITS},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
]

#VALIDATION
class ToolRequestError(Exception):
    """The model asked for something we won't run."""


def type_ok(value, expected):
    # Exact type checks with no conversions: "6" (text) and True (a boolean) are rejected
    if expected == "string":
        return type(value) is str
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) in (int, float)
    return False


def validate_tool_call(name, arguments):
    """Check the tool name and arguments. Returns clean arguments or raises ToolRequestError."""
    if name not in TOOLS:
        raise ToolRequestError(f"Unknown tool '{name}'. Allowed tools: {list(TOOLS)}")
    if not isinstance(arguments, Mapping):
        raise ToolRequestError("Arguments must be a set of named values")

    params = TOOLS[name]["params"]
    extra = set(arguments) - set(params)
    if extra:
        raise ToolRequestError(f"Unexpected argument(s): {sorted(extra)}")

    clean = {}
    for param, rule in params.items():
        if param not in arguments:
            if rule["required"]:
                raise ToolRequestError(f"Missing required argument '{param}'")
            continue
        value = arguments[param]
        if not type_ok(value, rule["type"]):
            raise ToolRequestError(f"Argument '{param}' must be a {rule['type']}, got {value!r}")
        if "allowed" in rule and value not in rule["allowed"]:
            raise ToolRequestError(f"Argument '{param}' must be one of {rule['allowed']}, got {value!r}")
        if "min" in rule and not rule["min"] <= value <= rule["max"]:
            raise ToolRequestError(f"Argument '{param}' must be from {rule['min']} to {rule['max']}, got {value!r}")
        clean[param] = value
    return clean


def execute_tool_call(name, arguments):
    """Validate, then run the tool. Never raises; returns (text for the model, log record)."""
    record = {"tool": name, "arguments": dict(arguments) if isinstance(arguments, Mapping) else arguments}
    try:
        clean_args = validate_tool_call(name, arguments)
    except ToolRequestError as err:
        record.update(status="rejected", error=str(err))
        return f"ERROR: {err}", record

    try:
        result = TOOLS[name]["function"](**clean_args)
    except Exception as err:  # the tool itself failed (bad value, product not found, etc.)
        record.update(status="failed", error=f"{type(err).__name__}: {err}")
        return f"ERROR: {err}", record

    record.update(status="ok", result=result)
    return json.dumps(result), record

#CONVERSATION LOOP 
def run_question(question):
    log = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL,
        "question": question,
        "tool_calls": [],
        "final_answer": None,
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for _ in range(MAX_ROUNDS):
        try:
            response = ollama.chat(model=MODEL, messages=messages, tools=TOOL_SCHEMAS, think=False)
        except Exception as err:  # Ollama not running, model missing, etc.
            log["final_answer"] = f"ERROR: could not reach the model ({err})"
            break

        messages.append(response.message)
        tool_calls = response.message.tool_calls or []

        if not tool_calls:  # no tool needed: this is the final answer
            answer = response.message.content or ""
            if "</think>" in answer:  # hide leftover reasoning text from qwen3
                answer = answer.split("</think>")[-1].strip()
            log["final_answer"] = answer
            break

        for call in tool_calls:
            result_text, record = execute_tool_call(call.function.name, call.function.arguments)
            log["tool_calls"].append(record)
            messages.append({"role": "tool", "content": result_text, "tool_name": call.function.name})
    else:
        log["final_answer"] = "ERROR: stopped after too many tool rounds"

    save_and_print(log)
    return log


def simulate_bad_request(description, name, arguments):
    """Send a bad tool request straight to the validator, to show it gets blocked."""
    log = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": "SIMULATED (no model call)",
        "question": description,
        "tool_calls": [],
        "final_answer": None,
    }
    result_text, record = execute_tool_call(name, arguments)
    log["tool_calls"].append(record)
    log["final_answer"] = result_text
    save_and_print(log)


#LOGGING
def save_and_print(log):
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log, default=str) + "\n")

    print("=" * 70)
    print("QUESTION:", log["question"])
    if not log["tool_calls"]:
        print("TOOLS:    none")
    for rec in log["tool_calls"]:
        outcome = rec.get("result", rec.get("error"))
        print(f"TOOL:     {rec['tool']}  ARGS: {rec['arguments']}")
        print(f"          -> {rec['status']}: {outcome}")
    print("ANSWER:  ", log["final_answer"])


#TEST RUN
TEST_QUESTIONS = [
    "How much is the Senior Dog Formula, and do you have it in stock?",      # lookup_product
    "What's the total for 3 bags of Puppy Kibble with a 10% discount?",       # lookup_product + calculate_order_total
    "How many kilograms is a 30 pound bag of dog food?",                      # convert_weight
    "What is a good name for a golden retriever puppy?",                      # no tool
    "Is the Reflective Leash in stock?",                                      # lookup (0 in stock)
    "What is the price of the Catnip Mouse?",                                 # product not found
]


def main():
    if len(sys.argv) > 1:
        run_question(" ".join(sys.argv[1:]))
        return

    for question in TEST_QUESTIONS:
        run_question(question)

    # Bad requests sent directly to the validator
    simulate_bad_request("SIMULATED: unknown tool", "delete_all_products", {})
    simulate_bad_request("SIMULATED: quantity as text", "calculate_order_total",
                         {"unit_price_cents": 2499, "quantity": "6"})
    simulate_bad_request("SIMULATED: quantity out of range", "calculate_order_total",
                         {"unit_price_cents": 2499, "quantity": 50})
    simulate_bad_request("SIMULATED: extra argument", "lookup_product",
                         {"product_name": "Puppy Kibble", "run_code": "import os"})
    simulate_bad_request("SIMULATED: unit not allowed", "convert_weight",
                         {"value": 10, "from_unit": "lb", "to_unit": "stones"})


if __name__ == "__main__":
    main()