"""Short names of triggers and generators; any other name is an import path (`package.module.Class`)."""

import importlib
from typing import Any

TRIGGERS = {
    "edit_then_verify": "minisweagent.intervention.triggers.fixed.EditThenVerifyTrigger",
    "patch_then_read": "minisweagent.intervention.triggers.fixed.PatchThenReadTrigger",
    "search_then_read": "minisweagent.intervention.triggers.fixed.SearchThenReadTrigger",
    "multi": "minisweagent.intervention.triggers.multi.MultiTrigger",
    "surprisal": "minisweagent.intervention.triggers.surprisal.trigger.SurprisalTrigger",
}
GENERATORS = {"model": "minisweagent.intervention.generators.ModelCommandGenerator"}


def import_class(spec: str, mapping: dict[str, str]) -> type:
    module_name, class_name = mapping.get(spec, spec).rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


def load_trigger(spec: str, kwargs: dict[str, Any]):
    """The trigger named `spec`, with its name set (the key of its prompts)."""
    trigger = import_class(spec, TRIGGERS)(**kwargs)
    trigger.name = spec
    return trigger
