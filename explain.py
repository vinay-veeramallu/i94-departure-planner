"""Optional local LLM integration; numerical decisions stay outside the LLM."""
import json
from urllib.request import Request, urlopen

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
SCHEMA = {
    "type": "object",
    "properties": {"focus": {"type": "string", "enum": ["tradeoff", "uncertainty", "scope"]}},
    "required": ["focus"],
    "additionalProperties": False,
}


def explanation(decision: dict, focus: str = "tradeoff", *, units: str = "vehicles", scope: str = "one I‑94 sensor") -> str:
    if decision["too_close"]:
        first = "The two lowest forecasts are too close to call. There is no clear winner in this window."
    else:
        first = f"{decision['hour']} has the lowest estimated count in this window."
    details = {
        "tradeoff": f"The lowest two forecasts differ by about {decision['difference']:,} {units}.",
        "uncertainty": "The comparison uses a validation-error heuristic, not a confidence interval.",
        "scope": f"This comparison covers {scope} using historical data, not live traffic or travel time.",
    }
    return f"{first} {details[focus]}"


def local_llm_focus(decision: dict, model: str, post=urlopen) -> str:
    """Let the LLM choose the emphasis, never the recommendation or its numbers."""
    payload = {
        "model": model, "stream": False, "format": SCHEMA, "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": "Select one explanation focus: uncertainty when too_close is true; otherwise tradeoff or scope. Return only the JSON object."},
            {"role": "user", "content": json.dumps(decision)},
        ],
    }
    request = Request(OLLAMA_CHAT_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with post(request, timeout=8) as response:
        message = json.load(response)["message"]["content"]
    parsed = json.loads(message)
    if (not isinstance(parsed, dict) or set(parsed) != {"focus"}
            or parsed["focus"] not in SCHEMA["properties"]["focus"]["enum"]):
        raise ValueError("Unexpected local LLM response")
    return parsed["focus"]
