"""Exactly-one function call parsing against declared JSON schemas; harness neutral."""
from copy import deepcopy
import json

from jinja2 import Template

# Description and argument order match SWE-agent tools/commands.py.
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "runs the given command directly in bash",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The bash command to execute."}}, "required": ["command"]}}}


class ParseError(ValueError):
    """The response cannot be executed; message is the feedback shown to the model."""


def parse_function_call(response, tools, format_error_template: str | None = None) -> tuple[str, str, dict]:
    """Return (tool_call_id, name, arguments) or raise ParseError."""
    def fail(message, code):
        if format_error_template:
            message = Template(format_error_template).render(error_code=code, exception_message=message)
        return ParseError(message)
    calls = response.choices[0].message.tool_calls or []
    if len(calls) != 1:
        text = ("Your last output did not use any tool calls! Please make sure your output includes exactly _ONE_ function call! "
                "You must invoke the function directly using the function call format. If finished, use submit."
                if not calls else "Your last output included multiple tool calls! Please include a thought and exactly _ONE_ function call.")
        raise fail(text, "missing" if not calls else "multiple")
    call = calls[0]
    name = call.function.name
    schema = next((t["function"]["parameters"] for t in tools if t["function"]["name"] == name), None)
    if schema is None:
        raise fail(f"Command '{name}' not found in list of available commands.", "invalid_command")
    try:
        args = json.loads(call.function.arguments) if isinstance(call.function.arguments, str) else call.function.arguments
    except (ValueError, TypeError):
        raise fail("Tool call arguments are not valid JSON.", "invalid_json") from None
    if not isinstance(args, dict) or set(args) - set(schema["properties"]) or set(schema["required"]) - set(args):
        raise fail(f"Invalid or unexpected arguments for {name}; use only its declared arguments.", "unexpected_arg")
    for key, value in args.items():
        kind = schema["properties"][key]["type"]
        if (kind == "string" and not isinstance(value, str)) or (kind == "integer" and type(value) is not int):
            raise fail(f"Invalid {key}: expected {kind}.", "invalid_type")
    return call.id, name, deepcopy(args)
