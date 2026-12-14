import json
from copy import deepcopy


def _same_tool_calls(raw, normalized):
    if not isinstance(raw, list) or not isinstance(normalized, list) or len(raw) != len(normalized):
        return False
    for index, (call, target) in enumerate(zip(raw, normalized)):
        if not isinstance(call, dict) or call.keys() - {"id", "function", "type", "index"}:
            return False
        if call.get("type", "function") != "function":
            return False
        if "index" in call and (type(call["index"]) is not int or call["index"] != index):
            return False
        function = call.get("function")
        if not isinstance(function, dict) or function.keys() != {"name", "arguments"}:
            return False
        args = function["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return False
        if (call.get("id") != target["id"] or function["name"] != target["name"]
                or args != target["arguments"]):
            return False
    return True


def _remove_duplicate_message(message, response):
    for key, canonical in (("reasoning_content", "reasoning"), ("content", "content")):
        value = message.get(key)
        if isinstance(value, str) and value == response.get(canonical):
            del message[key]
    if _same_tool_calls(message.get("tool_calls"), response.get("tool_calls")):
        del message["tool_calls"]


def teacher_reply_view(reply_dict):
    """Copy a reply for Teacher input and remove only known raw duplicates and envelope fields."""
    view = deepcopy(reply_dict)
    response, raw = view.get("response"), view.get("raw")
    if not response or view.get("issue") or view.get("issue_kind") or not isinstance(raw, dict):
        return view

    if "choices" in raw:
        choices = raw["choices"]
        if (not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
                or not isinstance(choices[0].get("message"), dict)):
            return view
        choice = choices[0]
        _remove_duplicate_message(choice["message"], response)
        if "finish_reason" in choice and choice["finish_reason"] == view.get("finish_reason"):
            del choice["finish_reason"]
        for key in ("logprobs", "matched_stop"):
            if key in choice and choice[key] is None:
                del choice[key]
        usage = raw.get("usage")
        canonical_usage = view.get("usage", {})
        if isinstance(usage, dict) and all(k in canonical_usage and canonical_usage[k] == v for k, v in usage.items()):
            del raw["usage"]
        raw.pop("id", None)
        raw.pop("created", None)
        if raw.get("object") == "chat.completion":
            del raw["object"]
    elif (raw.get("status") == "completed" and isinstance(raw.get("output"), list)
          and not raw.get("error") and not raw.get("incomplete_details")):
        from rsiforteaching.integrations.azure_openai import visible_response
        try:
            if visible_response(raw["output"]).model_dump() == response:
                del raw["output"]
        except (ValueError, TypeError, KeyError, AttributeError):
            pass  # Preserve unrecognized evidence.
    elif {"reasoning_content", "content", "tool_calls", "sample_stop"} <= raw.keys():
        _remove_duplicate_message(raw, response)
    return view
