"""LivePlan ("Monitor, Detect, Advise"; Agent-Planner, the git submodule in `modules/agent_planner`) as a baseline.

Ported from its SWE-bench Pro integration (`SWE-bench_Pro-os/SWE-agent/sweagent/agent/agents.py`, `config/refiner.yaml`):
before each step its monitor maps the planned commands to phases and checks its rules. On a firing
- blocking rule: the planned message leaves the history (kept in the record) and the step does not count;
- non-blocking rule: the commands run;
then a user message: the monitor's, or (mode `refiner`, outside the cooldown) the refiner's `[Plan Refiner Guidance]`.
See design section 22.
"""

import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from minisweagent.agents.default import AgentConfig, DefaultAgent
from minisweagent.intervention.agent import InterventionStats
from minisweagent.models.utils.content_string import get_content_string

AGENT_PLANNER = Path(__file__).parents[1] / "modules" / "agent_planner"
sys.path.insert(0, str(AGENT_PLANNER))  # its packages import themselves as top-level plan_monitor and plan_refiner

from plan_monitor import ActionEvent, StatefulPhaseMonitor  # noqa: E402
from plan_refiner import PlanRefiner, RefinerConfig, RefinerInput  # noqa: E402
from plan_refiner.models import OpenRouterModel  # noqa: E402


class LivePlanAgentConfig(AgentConfig):
    liveplan_mode: Literal["refiner", "monitor"] = "refiner"
    """refiner: LivePlan; monitor: the monitor's messages only (no LLM)."""
    rules_config: str = "default_rules"
    """A name in plan_monitor/config, or an absolute path."""
    refiner_config: str = "config/default.yaml"
    """Prompt and settings of the refiner: a path in plan_refiner, or an absolute path."""
    refiner_model: dict[str, Any] | None = None
    """`model_name`, `model_kwargs`, `set_cache_control` of the refiner (None: the model in `refiner_config`)."""


class LivePlanAgent(DefaultAgent):
    def __init__(self, *args, config_class: type = LivePlanAgentConfig, **kwargs):
        super().__init__(*args, config_class=config_class, **kwargs)
        self.monitor = StatefulPhaseMonitor(enable_rules=True, rules_config=self.config.rules_config)
        self.refiner = None
        if self.config.liveplan_mode == "refiner":
            model = (
                OpenRouterModel(**self.config.refiner_model)
                if self.config.refiner_model
                else PlanRefiner.create_model_from_config(self.config.refiner_config)
            )
            self.refiner = PlanRefiner(model, config=RefinerConfig(template_path=self.config.refiner_config))
            self.refiner_model_name = (self.config.refiner_model or self.refiner.template["external_planner"]["model"])[
                "model_name"
            ]
        self.trajectory: list[tuple] = []
        """(event, thought, observation) of the steps that ran, for the refiner."""
        self.last_refinement_step = -100
        self.last_guidance = None
        self.triggers_since_refinement = 0
        self.n_blocking = 0
        self.stats = InterventionStats()
        git = subprocess.run(["git", "-C", str(AGENT_PLANNER), "rev-parse", "HEAD"], capture_output=True, text=True)
        self.agent_planner_commit = git.stdout.strip()

    def execute_actions(self, message: dict) -> list[dict]:
        planned = [action["command"] for action in message.get("extra", {}).get("actions", [])]
        thought = message.get("content") or ""
        event = ActionEvent(step_index=len(self.trajectory), command="\n".join(planned))
        start = time.time()
        result = self.monitor.check_step_pre_emptively(event, thought=thought)
        record = {"method": "liveplan", "mode": self.config.liveplan_mode, "planned_commands": planned}
        record["monitor_latency_ms"] = round((time.time() - start) * 1000, 2)
        if result is None or not (texts := result.get_all_messages()):
            return self._run(message, event, thought)
        blocking = result.should_block_and_refine()
        record |= {"rules": [m.rule_id for m in result.rule_matches], "blocking": blocking, "monitor_message": texts[0]}
        if blocking:
            self.messages.remove(message)
            record["planned_message"] = message
            observations = []
        else:
            observations = self._run(message, event, thought)
        content = texts[0] if self.refiner is None else self.refine(result.rule_matches, texts[0], event, record)
        self.stats.n_interventions += 1
        self.n_blocking += blocking
        for rule in record["rules"]:
            self.stats.by_trigger[rule] = self.stats.by_trigger.get(rule, 0) + 1
        return observations + self.add_messages(
            self.model.format_message(role="user", content=content, extra={"intervention": record})
        )

    def _run(self, message: dict, event: ActionEvent, thought: str) -> list[dict]:
        observations = super().execute_actions(message)
        self.trajectory.append((event, thought, "\n".join(get_content_string(o) for o in observations)))
        return observations

    def refine(self, rule_matches: list, monitor_message: str, event: ActionEvent, record: dict) -> str:
        """The refiner's guidance, or the monitor's message within the cooldown (as LivePlan's `_call_refiner`)."""
        min_steps = self.refiner.config.min_steps_between_refinements
        if event.step_index - self.last_refinement_step < min_steps and self.triggers_since_refinement < min_steps:
            self.triggers_since_refinement += 1
            record["source"] = "monitor"
            return monitor_message
        state_summary = PlanRefiner.build_state_summary_from_monitor(
            self.monitor, rule_matches=rule_matches, exclude_rule_patterns=["plan_compliance"]
        )
        refiner_input = RefinerInput(
            issue_description=self.extra_template_vars["task"],
            trajectory=PlanRefiner.build_trajectory_steps(self.trajectory),
            state_summary=state_summary,
            last_refinement_guidance=self.last_guidance,
            last_refinement_step=self.last_refinement_step,
        )
        output = self.refiner.refine_plan(refiner_input, current_step=event.step_index)
        content = monitor_message
        if output.raw_response:
            content = f"[Plan Refiner Guidance]\n\n{output.new_plan or output.raw_response}"
        self.stats.generator_calls += 1
        self.stats.generator_cost += output.usage.get("cost", 0.0)
        record |= {
            "source": "refiner",
            "refiner": {
                "model_name": self.refiner_model_name,
                "cost": output.usage.get("cost", 0.0),
                "usage": output.usage,
                "raw_response": output.raw_response,
                "state_summary": asdict(state_summary),
            },
        }
        self.last_refinement_step = event.step_index
        self.triggers_since_refinement = 0
        if output.new_plan:
            self.last_guidance = output.new_plan
        return content

    def serialize(self, *extra_dicts) -> dict:
        info = {
            "intervention_stats": asdict(self.stats),
            "liveplan": {
                "agent_planner_commit": self.agent_planner_commit,
                "mode": self.config.liveplan_mode,
                "rules_config": self.config.rules_config,
                "refiner_config": self.config.refiner_config,
                "n_blocking": self.n_blocking,
            },
        }
        return super().serialize({"info": info}, *extra_dicts)
