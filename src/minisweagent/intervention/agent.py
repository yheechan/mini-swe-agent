"""Agent that can intervene before its planned commands run.

A trigger (`intervention.triggers`) decides *when*, a method (`intervention.methods`: inject, hijack, both) *how*;
under hijack and both a generator (`intervention.generators`) writes the command. Prompts are kept per trigger
(`intervention.prompts`).
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from jinja2 import StrictUndefined, Template
from pydantic import model_validator

from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.exceptions import FormatError
from minisweagent.intervention import prompts
from minisweagent.intervention.methods import METHODS
from minisweagent.intervention.registry import GENERATORS, import_class, load_trigger


class InterventionAgentConfig(AgentConfig):
    prompts: dict[str, dict[str, str]] = {}
    """Per trigger name: `inject`, `hijack`, `both` (shown to the agent) and `generator` (the generator's prompt).
    They get the trigger's reason, `planned_commands` and the generator's `command`; the generator's also
    `trajectory`."""
    intervention_method: Literal["inject", "hijack", "both"] = "inject"
    max_interventions: int = 0
    """Stop intervening after this many interventions (0 = no limit)."""
    trigger_class: str = "edit_then_verify"
    """When to intervene: a name from `registry.TRIGGERS` or an import path."""
    trigger_kwargs: dict[str, Any] = {}
    generator_class: str = "model"
    """Who writes the command of a hijack or both: a name from `registry.GENERATORS` or an import path."""
    generator_kwargs: dict[str, Any] = {}
    reviewer_timeout: int | None = None
    """Timeout in seconds of the generator's command (None: the environment's timeout)."""

    @model_validator(mode="before")
    @classmethod
    def _legacy_prompts(cls, data: Any) -> Any:
        return prompts.from_legacy(data) if isinstance(data, dict) else data

    @model_validator(mode="after")
    def _prompts_complete(self) -> "InterventionAgentConfig":
        names = prompts.trigger_names(self.trigger_class, self.trigger_kwargs)
        method = METHODS[self.intervention_method]
        if missing := prompts.missing(self.prompts, names, method.name, method.needs_generator):
            raise ValueError(f"Missing prompts for intervention_method {method.name!r}: {', '.join(missing)}")
        return self


@dataclass
class InterventionStats:
    n_interventions: int = 0
    n_generator_failures: int = 0
    generator_calls: int = 0
    generator_cost: float = 0.0
    by_trigger: dict[str, int] = field(default_factory=dict)


class InterventionAgent(DefaultAgent):
    def __init__(self, *args, config_class: type = InterventionAgentConfig, **kwargs):
        super().__init__(*args, config_class=config_class, **kwargs)
        self.trigger = load_trigger(self.config.trigger_class, self.config.trigger_kwargs)
        self.method = METHODS[self.config.intervention_method]()
        self.generator = None
        if self.method.needs_generator:
            self.generator = import_class(self.config.generator_class, GENERATORS)(**self.config.generator_kwargs)
        self.stats = InterventionStats()

    def execute_actions(self, message: dict) -> list[dict]:
        limited = 0 < self.config.max_interventions <= self.stats.n_interventions
        if not limited and (reason := self.trigger.check(self, message)) is not None:
            self.trigger.intervened()
            if (added := self.intervene(message, reason)) is not None:
                return added
        observations = super().execute_actions(message)
        if not limited and (reason := self.trigger.check_after(self, message, observations)) is not None:
            return self.undo(message, observations, reason)
        self.trigger.update(self, message, observations)
        return observations

    def undo(self, message: dict, observations: list[dict], reason: dict) -> list[dict]:
        """The trigger undid the step that ran (`check_after`): its outputs leave the history (kept in the record)
        and the agent intervenes as if the step had not run."""
        del self.messages[len(self.messages) - len(observations) :]
        self.trigger.intervened()
        if (added := self.intervene(message, reason | {"undone_observations": observations})) is not None:
            return added
        return self.add_messages(*self.model.format_observation_messages(message, [], self.get_template_vars()))

    def intervene(self, message: dict, reason: dict) -> list[dict] | None:
        """Add the intervention instead of running the planned commands.

        None if the generator gave no command; its call (cost, response) is then kept in `extra.generator_failure`
        of the planned message.
        """
        reason = {"trigger": self.trigger.name} | reason
        planned = [action["command"] for action in message.get("extra", {}).get("actions", [])]
        record = {"method": self.method.name, "planned_commands": planned, **reason}
        trigger_prompts = self.config.prompts[reason["trigger"]]
        command = ""
        if self.generator is not None:
            command = self.generate(trigger_prompts["generator"], reason, record)
            if not command:
                message["extra"]["generator_failure"] = record
                return None
        self.stats.n_interventions += 1
        self.stats.by_trigger[reason["trigger"]] = self.stats.by_trigger.get(reason["trigger"], 0) + 1
        template_vars = self.get_template_vars(**reason, planned_commands=planned, command=command)
        content = Template(trigger_prompts[self.method.name], undefined=StrictUndefined).render(**template_vars)
        added, generated = self.method.apply(self, message, record, content, command)
        if generated is not None:
            self.trigger.follow(self, *generated)
        return added

    def generate(self, template: str, reason: dict, record: dict) -> str:
        """The generator's command ('' if it gave none); its call goes to `record["generator"]`."""
        self.stats.generator_calls += 1
        command = ""
        try:
            command, record["generator"] = self.generator.generate(self, template, reason)
        except FormatError as e:
            failed = e.messages[0]
            record["generator"] = {"cost": failed.get("extra", {}).get("cost", 0.0), "message": failed}
            self.logger.warning(f"The generator gave no command: {failed.get('content')}")
        self.stats.generator_cost += record["generator"].get("cost", 0.0)
        if isinstance(command, str) and command.strip():
            return command
        self.stats.n_generator_failures += 1
        return ""

    def serialize(self, *extra_dicts) -> dict:
        info = {"intervention_stats": asdict(self.stats), "trigger": self.trigger.info}
        return super().serialize({"info": info}, *extra_dicts)
