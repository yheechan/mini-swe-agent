"""How to intervene, instead of running the agent's planned commands.

- inject: the planned commands are not executed; the agent gets the prompt and writes the next command itself
- hijack: the planned commands are not executed; the generator's command runs instead, after a note
- both: the planned message leaves the agent's history; the agent gets the prompt as a request, and the generator's
  message, with its command, is added as the agent's answer and runs
"""

from minisweagent.agents.default import DefaultAgent


class Method:
    name: str = ""
    needs_generator: bool = False

    def apply(
        self, agent: DefaultAgent, message: dict, record: dict, content: str, command: str
    ) -> tuple[list[dict], tuple[dict, list[dict]] | None]:
        """Add the intervention's messages (and run the generator's `command`). Returns the messages added, and the
        message carrying the generator's command that ran with its outputs (for the trigger), or None."""
        raise NotImplementedError


def _not_executed(agent: DefaultAgent, message: dict) -> list[dict]:
    """The planned message's commands, marked as not executed."""
    return agent.model.format_observation_messages(message, [], agent.get_template_vars())


def _run(agent: DefaultAgent, message: dict, command: str) -> list[dict]:
    """Run the generator's command and add its output after `message`."""
    outputs = [agent.env.execute({"command": command}, timeout=agent.config.reviewer_timeout)]
    return agent.add_messages(*agent.model.format_observation_messages(message, outputs, agent.get_template_vars()))


class Inject(Method):
    name = "inject"

    def apply(self, agent, message, record, content, command):
        note = agent.model.format_message(role="user", content=content, extra={"intervention": record})
        return agent.add_messages(*_not_executed(agent, message), note), None


class Hijack(Method):
    name = "hijack"
    needs_generator = True

    def apply(self, agent, message, record, content, command):
        note = agent.model.format_message(
            role="user", content=content, extra={"intervention": record, "actions": [{"command": command}]}
        )
        added = agent.add_messages(*_not_executed(agent, message), note)
        outputs = _run(agent, note, command)
        return added + outputs, (note, outputs)


class Both(Method):
    name = "both"
    needs_generator = True

    def apply(self, agent, message, record, content, command):
        generated = record["generator"]["message"]
        if generated.get("role") != "assistant" or bool(generated.get("tool_calls")) != bool(message.get("tool_calls")):
            raise ValueError(
                "intervention_method 'both' needs the agent's and the generator's models to share a format"
            )
        agent.messages.remove(message)
        record["planned_message"] = message
        action = generated["extra"]["actions"][0]
        written = {
            "role": "assistant",
            "content": generated.get("content"),
            **({"tool_calls": generated["tool_calls"][:1]} if generated.get("tool_calls") else {}),
            "extra": {"actions": [action], "intervention": record},
        }
        added = agent.add_messages(agent.model.format_message(role="user", content=content), written)
        outputs = _run(agent, written, action["command"])
        return added + outputs, (written, outputs)


METHODS: dict[str, type[Method]] = {method.name: method for method in (Inject, Hijack, Both)}
