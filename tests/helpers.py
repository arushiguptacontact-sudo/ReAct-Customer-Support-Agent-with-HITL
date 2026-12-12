"""A scripted stand-in for the model, and shortcuts for building conversations."""

import itertools
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_ids = itertools.count()


class ScriptedModel(BaseChatModel):
    """Replies with each scripted message in turn and records what it was sent."""

    script: list[Any]
    seen: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def calls(name, _id=None, **arguments):
    call = {"name": name, "args": arguments, "id": _id or f"call_{next(_ids)}"}
    return AIMessage("", tool_calls=[call])


def result(call_message, text, **kwargs):
    call = call_message.tool_calls[0]
    return ToolMessage(text, tool_call_id=call["id"], name=call["name"], **kwargs)


def customer(text="please help"):
    return HumanMessage(text)
