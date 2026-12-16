"""Who writes the command of a hijack or both."""

import json

from jinja2 import StrictUndefined, Template

from minisweagent.agents.default import DefaultAgent
from minisweagent.models import get_model
from minisweagent.models.utils.content_string import get_content_string


class ModelCommandGenerator:
    """Asks a model (e.g. a bigger one) for one command, given the agent's trajectory so far."""

    def __init__(self, *, model: dict):
        self.model = get_model(config=model)

    def generate(self, agent: DefaultAgent, template: str, reason: dict) -> tuple[str, dict]:
        """The command, and what to record about how it was made. `template` gets the reason and `trajectory`."""
        trajectory = [
            {"role": m.get("role") or m.get("type"), "content": get_content_string(m)}
            for m in agent.messages[:-1]  # the last message holds the planned commands, which will not run
            if m.get("role") != "system"
        ]
        prompt = Template(template, undefined=StrictUndefined).render(
            trajectory=json.dumps(trajectory, indent=1, ensure_ascii=False), **reason
        )
        message = self.model.query([self.model.format_message(role="user", content=prompt)])
        info = {"model_name": self.model.config.model_name, "cost": message.get("extra", {}).get("cost", 0.0)}
        return message["extra"]["actions"][0]["command"], info | {"message": message}
