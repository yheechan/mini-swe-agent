"""The prompts of an intervention, one place per trigger:

    prompts:
      <trigger>: {inject: ..., hijack: ..., both: ..., generator: ...}

`<trigger>` is the trigger's name in the config (`trigger_class`, or an entry of `multi`). Configs of earlier runs
kept them elsewhere; `from_legacy` maps those fields here, as the old lookup resolved them.
"""

from typing import Any

METHOD_NAMES = ("inject", "hijack", "both")


def trigger_names(trigger_class: str, trigger_kwargs: dict[str, Any]) -> list[str]:
    """The names whose prompts a run can use: the trigger, or each trigger of `multi`."""
    if trigger_class != "multi":
        return [trigger_class]
    return [spec if isinstance(spec, str) else spec["class"] for spec in trigger_kwargs.get("triggers", [])]


def from_legacy(data: dict[str, Any]) -> dict[str, Any]:
    """Map the old prompt fields onto `prompts`:

    - `<method>_template` (inject, hijack, both): every trigger without its own
    - `templates[trigger][method]`: that trigger
    - `generator_kwargs.template`: every trigger without its own generator prompt
    - `generator_kwargs.templates[trigger]`: that trigger

    A prompt given both in `prompts` and in an old field, with different texts, is an error.
    """
    data = dict(data)
    shared = {m: data.pop(f"{m}_template") for m in METHOD_NAMES if f"{m}_template" in data}
    templates = data.pop("templates", None) or {}
    generator_kwargs = dict(data.get("generator_kwargs") or {})
    generator_shared = generator_kwargs.pop("template", None)
    generator_templates = generator_kwargs.pop("templates", None) or {}
    if not (shared or templates or generator_shared or generator_templates):
        return data
    names = trigger_names(data.get("trigger_class", "edit_then_verify"), data.get("trigger_kwargs") or {})
    prompts = {name: dict(slots) for name, slots in (data.get("prompts") or {}).items()}
    for name in dict.fromkeys([*names, *templates, *generator_templates]):
        slots = {m: templates.get(name, {}).get(m) or shared.get(m) for m in METHOD_NAMES}
        slots["generator"] = generator_templates.get(name, generator_shared)
        for slot, text in slots.items():
            if text is None:
                continue
            if prompts.get(name, {}).get(slot, text) != text:
                raise ValueError(f"The prompt {name}.{slot} is given both in `prompts` and in an old field")
            prompts.setdefault(name, {})[slot] = text
    return data | {"prompts": prompts, "generator_kwargs": generator_kwargs}


def missing(prompts: dict[str, dict[str, str]], names: list[str], method: str, needs_generator: bool) -> list[str]:
    """The prompts a run needs but does not have, as `trigger.slot`."""
    slots = [method, "generator"] if needs_generator else [method]
    return [f"{name}.{slot}" for name in names for slot in slots if not prompts.get(name, {}).get(slot)]
