"""Intervention agent with the user in the loop, to watch interventions live (see `intervention` and `interactive`)."""

from minisweagent.agents.interactive import InteractiveAgent, InteractiveAgentConfig
from minisweagent.agents.intervention import InterventionAgent, InterventionAgentConfig


class InteractiveInterventionAgentConfig(InterventionAgentConfig, InteractiveAgentConfig):
    pass


class InteractiveInterventionAgent(InterventionAgent, InteractiveAgent):
    def __init__(self, *args, config_class: type = InteractiveInterventionAgentConfig, **kwargs):
        super().__init__(*args, config_class=config_class, **kwargs)
