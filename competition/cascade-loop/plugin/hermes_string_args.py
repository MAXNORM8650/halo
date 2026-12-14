"""vLLM tool parser: `hermes`, also accepting tool calls whose "arguments" is a JSON object inside a string.

Nemotron-Cascade-8B-CodeRL and models trained from it often write {"name": f, "arguments": "{...}"}. The stock parser
passes that on as a string, and Halo refuses the call unrun. Only the encoding is changed: a string that does not decode
to an object is passed on as it is. Non-streaming requests only, which is what Halo's evaluator sends.
Load with --tool-parser-plugin <this file> --tool-call-parser hermes_string_args.
"""

import json

from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser


def unwrap(arguments: str) -> str:
    inner = json.loads(arguments)
    if not isinstance(inner, str):
        return arguments
    try:
        return inner if isinstance(json.loads(inner), dict) else arguments
    except json.JSONDecodeError:
        return arguments


@ToolParserManager.register_module("hermes_string_args")
class HermesStringArgsToolParser(Hermes2ProToolParser):
    def extract_tool_calls(self, model_output, request):
        info = super().extract_tool_calls(model_output, request)
        for call in info.tool_calls:
            call.function.arguments = unwrap(call.function.arguments)
        return info
