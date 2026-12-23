import json
import pickle
import subprocess
from pathlib import Path

import networkx as nx
import pytest

from minisweagent.agents.intervention import InterventionAgent
from minisweagent.config import get_config_from_spec
from minisweagent.environments.local import LocalEnvironment
from minisweagent.intervention.triggers.surprisal.embedding import FastTextEmbedder
from minisweagent.intervention.triggers.surprisal.ngram import NGramModel
from minisweagent.intervention.triggers.surprisal.reference import Reference
from minisweagent.intervention.triggers.surprisal.rollback import GitCheckpoint
from minisweagent.intervention.triggers.surprisal.scoring import StepScorer, When
from minisweagent.intervention.triggers.surprisal.targets import Argmax, Sample, TopK
from minisweagent.intervention.triggers.surprisal.units import UnitExtractor
from minisweagent.models.test_models import DeterministicToolcallModel
from minisweagent.modules.anomaly_detector.src.markov import NOVEL, ReferenceModel
from minisweagent.modules.sfg_constructor.src.construct import Clusterer, to_reference_graph
from minisweagent.modules.sfg_constructor.src.trajectories import Step, with_action_onehot
from minisweagent.utils.serialize import recursive_merge
from tests.agents.test_intervention import AGENT_CONFIG, SUBMIT, TOOLCALL_MODEL, interventions, toolcall_outputs

fasttext = pytest.importorskip("fasttext")

IID = "instance_flipt-io__flipt-0000"
COMMANDS = {
    "search": "grep -rn foo lib",
    "read": "cat lib/a.py",
    "execute": "python repro.py",
    "edit": "sed -i s/a/b/ lib/a.py",
    "test": "python -m pytest tests",
    "submit": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
}
#: the reference's runs, by kind: read is followed by execute 5 times and by edit 2 times
RUNS = [["search", "read", "execute", "edit", "test", "submit"]] * 3 + [
    ["read", "execute", "read", "edit", "test", "submit"]
] * 2
COMMAND_LIST = ["edit", "execute", "nav", "read", "search", "submit", "test"]


@pytest.fixture(scope="module")
def steering(tmp_path_factory) -> dict:
    """trigger_kwargs for a reference of flipt, fold 0, built with sfg_constructor from RUNS, and a tiny fastText."""
    root = tmp_path_factory.mktemp("steering")
    units = {kind: UnitExtractor().units(0, command)[0] for kind, command in COMMANDS.items()}
    (root / "corpus.txt").write_text("\n".join(u.text for u in units.values()) * 20)
    fasttext.train_unsupervised(
        str(root / "corpus.txt"), model="skipgram", dim=8, minCount=1, epoch=1, thread=1, verbose=0
    ).save_model(str(root / "ft.bin"))
    embedder = FastTextEmbedder(str(root / "ft.bin"))
    clusterer = Clusterer(0.8, 0.99)
    for r, run in enumerate(RUNS):
        clusterer.add_trajectory(f"run{r}")
        steps = [
            Step(f"run{r}.s{i}", i, units[k].text, "", embedder.embed([units[k].text])[0], k) for i, k in enumerate(run)
        ]
        for i, step in enumerate(with_action_onehot(steps, COMMAND_LIST)):
            clusterer.add_step(step.vector, step.step_id, f"run{r}", i, step.text)
    clusterer.merge_similar_clusters()
    fold = root / "reference/flipt/fold_0"
    fold.mkdir(parents=True)
    (fold / "fold_0.reference_cluster.pkl").write_bytes(pickle.dumps(clusterer))
    nx.write_gml(to_reference_graph(clusterer), fold / "fold_0.reference_graph.gml")
    (fold / "fold_0.command_list.json").write_text(json.dumps({"commands": COMMAND_LIST}))
    (fold / "exp_configs.json").write_text(json.dumps({"assignment_threshold": 0.8, "merge_threshold": 0.99}))
    (root / "split.json").write_text(json.dumps({"assignment": {IID: 0}}))
    return {
        "reference_root": str(root / "reference"),
        "split": str(root / "split.json"),
        "fasttext_model": str(root / "ft.bin"),
        "instance_id": IID,
        "when": {"rule": "rank", "k": 1},
    }


@pytest.fixture
def reference(steering) -> Reference:
    return Reference(Path(steering["reference_root"]) / "flipt/fold_0")


def git_repo(path: Path) -> Path:
    (path / "lib").mkdir()
    (path / "lib/a.py").write_text("a = 1\n")
    (path / "b.py").write_text("b = 1\n")
    for command in ("git init -q", "git add .", "git -c user.name=t -c user.email=t@t commit -qm init"):
        subprocess.run(command, shell=True, cwd=path, check=True)
    return path


def make_agent(tmp_path: Path, steering: dict, *commands: str, **config) -> InterventionAgent:
    builtin = get_config_from_spec("swebench_surprisal.yaml")["agent"]
    builtin.pop("agent_class")
    agent_config = recursive_merge(AGENT_CONFIG, builtin, {"trigger_kwargs": steering}, config)
    model = DeterministicToolcallModel(outputs=toolcall_outputs(*commands))
    return InterventionAgent(model, LocalEnvironment(cwd=str(git_repo(tmp_path))), **agent_config)


def test_reference_has_one_cluster_per_kind(reference):
    assert sorted(reference.symbols.values()) == sorted(COMMANDS)
    assert [[reference.symbols[c] for c in s] for s in reference.sequences] == RUNS


def test_ngram_history_one_is_the_study_score(reference):
    study, ngram = ReferenceModel(reference.graph), NGramModel(reference.sequences, reference.sizes, 2)
    clusters = list(reference.symbols)
    for previous in [None, *clusters, NOVEL]:
        for current in [*clusters, NOVEL]:
            history = () if previous is None else (previous,)
            assert ngram.probability(history, current) == pytest.approx(study.probability(previous, current))
            # a history the reference never had falls back to the shorter one
            assert ngram.probability((NOVEL, *history), current) == pytest.approx(study.probability(previous, current))


def test_scorer_scales_and_ranks(reference):
    by_symbol = {s: c for c, s in reference.symbols.items()}
    scorer = StepScorer(reference, When(), [1, 2])
    read, execute, edit = by_symbol["read"], by_symbol["execute"], by_symbol["edit"]
    scores = scorer.score([read], [execute, NOVEL])
    assert (scores[0][1]["rank"], scores[0][1]["context"], scores[1][1]["rank"], scores[1][1]["context"]) == (
        1,
        0,
        7,
        1,
    )
    assert 0 < scores[0][1]["max"] < scores[1][1]["max"] <= 1
    assert 0 <= scores[0][1]["percentile"] < scores[1][1]["percentile"] <= 1
    # read -> execute: after search (3 runs) more likely than after edit (never)
    after_search = scorer.score([by_symbol["search"], read], [execute])[0][2]["surprisal"]
    assert after_search < scorer.score([edit, read], [execute])[0][2]["surprisal"]
    assert scorer.decide(scores) == (pytest.approx(scores[0][1]["max"]), False)
    rank = StepScorer(reference, When(rule="rank", k=1), [1])
    # in one step, a unit is scored given the step's earlier units: edit after execute is the most likely move
    assert rank.decide(rank.score([read], [execute, edit])) == (1, False)
    assert rank.decide(rank.score([read], [edit, execute])) == (2, True)


@pytest.mark.parametrize(
    ("selector", "planned", "expected"),
    [
        (Argmax(), "read", ("edit", {})),
        (Argmax(), "edit", ("read", {})),
        (TopK(k=2), "read", ("edit", {"candidates": [("edit", 0.3), ("test", 0.05)]})),
        (Argmax(targets=["test"]), "read", ("test", {})),
    ],
)
def test_selectors(selector, planned, expected):
    assert selector.select({"read": 0.5, "edit": 0.3, "submit": 0.15, "test": 0.05}, planned) == expected


def test_sample_draws_allowed_kinds_reproducibly():
    distribution = {"read": 0.5, "edit": 0.3, "submit": 0.15, "test": 0.05}
    draws = [Sample(seed=3).select(distribution, "read")[0] for _ in range(3)]
    many = {Sample(seed=s).select(distribution, "read")[0] for s in range(50)}
    assert len(set(draws)) == 1 and many == {"edit", "test"}


def test_checkpoint_restores_working_tree(tmp_path):
    git_repo(tmp_path)
    (tmp_path / "lib/a.py").write_text("a = 2\n")
    (tmp_path / "untracked.txt").write_text("u\n")
    env = LocalEnvironment(cwd=str(tmp_path))
    tree = GitCheckpoint.take(env)
    env.execute({"command": "echo x >> lib/a.py; rm b.py untracked.txt; echo n > new.py; chmod +x lib/a.py"})
    assert sorted(GitCheckpoint.restore(env, tree)) == ["b.py", "lib/a.py", "new.py", "untracked.txt"]
    assert (tmp_path / "lib/a.py").read_text() == "a = 2\n" and not (tmp_path / "new.py").exists()
    assert (tmp_path / "untracked.txt").read_text() == "u\n" and (tmp_path / "b.py").exists()
    assert env.execute({"command": "git status --short"})["output"] == " M lib/a.py\n?? untracked.txt\n"


def test_inject_steers_surprising_step(tmp_path, steering):
    agent = make_agent(
        tmp_path,
        steering,
        "cat lib/a.py",
        "python repro.py",
        "ls lib",
        "sed -i s/b/c/ b.py",
        "python -m pytest",
        SUBMIT,
    )
    agent.run("task")
    [record] = interventions(agent)
    assert (record["trigger"], record["previous_symbol"], record["planned_symbol"]) == ("surprisal", "execute", "nav")
    # after read, execute the reference most often edits (3 runs) rather than reads (2)
    assert (record["target"], record["planned_commands"], record["score"]) == ("edit", ["ls lib"], 7)
    note = next(m for m in agent.messages if "intervention" in m.get("extra", {}))
    assert "execute → nav is unusual" in note["content"] and "change the code" in note["content"]
    planned = [m["extra"]["surprisal"] for m in agent.messages if m.get("role") == "assistant"]
    assert [p["planned"]["fires"] for p in planned] == [False, False, True, False, False, False]
    assert [p["executed"]["units"][0]["symbol"] for p in planned[:2]] == ["read", "execute"]
    assert "executed" not in planned[2] and agent.trigger.info["reference_unit"] == "flipt/fold_0"
    # the target (edit) enters the history after the note, then the answer's own units
    assert planned[3]["planned"]["answers_inject"] and record["history_added"] in agent.trigger.history
    symbols = [agent.trigger.reference.symbols[c] for c in agent.trigger.history]
    assert symbols == ["read", "execute", "edit", "edit", "test"]


def test_hijack_generator_command_enters_history(tmp_path, steering):
    generator = {
        "model_class": TOOLCALL_MODEL,
        "model_name": "reviewer",
        "outputs": toolcall_outputs("python -m pytest tests"),
    }
    agent = make_agent(
        tmp_path,
        steering,
        "cat lib/a.py",
        "python repro.py",
        "ls lib",
        SUBMIT,
        intervention_method="hijack",
        generator_kwargs={"model": generator},
    )
    agent.run("task")
    assert [record["target"] for record in interventions(agent)] == ["edit"]
    note = next(m for m in agent.messages if "intervention" in m.get("extra", {}))
    assert note["extra"]["surprisal"]["executed"]["units"][0]["symbol"] == "test"
    assert [agent.trigger.reference.symbols[c] for c in agent.trigger.history] == ["read", "execute", "test"]


def test_rollback_of_step_that_turned_out_to_edit(tmp_path, steering):
    script = "python -c \"open('lib/a.py', 'w').write('changed')\""
    agent = make_agent(
        tmp_path, steering, "cat lib/a.py", script, "python repro.py", "sed -i s/b/c/ b.py", "python -m pytest", SUBMIT
    )
    agent.run("task")
    [record] = interventions(agent)
    assert (record["planned_symbol"], record["rolled_back"]) == ("edit", ["lib/a.py"])
    assert (tmp_path / "lib/a.py").read_text() == "a = 1\n"
    index = next(
        i for i, m in enumerate(agent.messages) if m.get("extra", {}).get("actions", [{}])[0].get("command") == script
    )
    assert len(record["undone_observations"]) == 1 and "not executed" in agent.messages[index + 1]["content"]
    surprisal = agent.messages[index]["extra"]["surprisal"]
    assert (surprisal["planned"]["units"][0]["symbol"], surprisal["rolled_back"]["units"][0]["symbol"]) == (
        "execute",
        "edit",
    )
    assert surprisal["planned"]["deferred"] and not surprisal["planned"]["fires"]
    symbols = [agent.trigger.reference.symbols[c] for c in agent.trigger.history]
    assert symbols == ["read", "execute", "execute", "edit", "test"]


def test_deferred_step_that_fires_only_as_static_runs(tmp_path, steering):
    # after read, execute: execute -> execute is not the most likely move, execute -> edit is
    script = "python -c \"open('lib/a.py', 'w').write('changed')\""
    agent = make_agent(tmp_path, steering, "cat lib/a.py", "python repro.py", script, "python -m pytest", SUBMIT)
    agent.run("task")
    assert interventions(agent) == [] and (tmp_path / "lib/a.py").read_text() == "changed"
    commands = [m.get("extra", {}).get("actions", [{}])[0].get("command") for m in agent.messages]
    surprisal = agent.messages[commands.index(script)]["extra"]["surprisal"]
    assert (surprisal["planned"]["deferred"], surprisal["planned"]["fires"], surprisal["executed"]["fires"]) == (
        True,
        True,
        False,
    )
    assert "rolled_back" not in surprisal
    assert [agent.trigger.reference.symbols[c] for c in agent.trigger.history] == ["read", "execute", "edit", "test"]


@pytest.mark.parametrize(("rollback", "rolled_back"), [(True, ["lib/a.py"]), (False, None)])
def test_edit_surprising_before_and_after_running(tmp_path, steering, rollback, rolled_back):
    """read -> edit is not the most likely move: with rollback the edit runs and is undone, without it never runs."""
    agent = make_agent(
        tmp_path,
        {**steering, "rollback": rollback},
        "cat lib/a.py",
        "sed -i s/a/z/ lib/a.py",
        "python repro.py",
        "sed -i s/b/c/ b.py",
        "python -m pytest",
        SUBMIT,
    )
    agent.run("task")
    [record] = interventions(agent)
    assert (record["planned_symbol"], record["rolled_back"]) == ("edit", rolled_back)
    assert (tmp_path / "lib/a.py").read_text() == "a = 1\n"
    commands = [m.get("extra", {}).get("actions", [{}])[0].get("command") for m in agent.messages]
    surprisal = agent.messages[commands.index("sed -i s/a/z/ lib/a.py")]["extra"]["surprisal"]
    assert (surprisal["planned"].get("deferred", False), "rolled_back" in surprisal) == (rollback, rollback)
    symbols = [agent.trigger.reference.symbols[c] for c in agent.trigger.history]
    assert symbols == ["read", "execute", "execute", "edit", "test"]


@pytest.mark.parametrize(("keep_kinds", "kept"), [([], False), (["patch"], True)])
def test_patch_write_kept(tmp_path, steering, keep_kinds, kept):
    """read -> patch fires after running: rolled back, unless patch is a kept kind."""
    write = "git diff > patch.txt"
    agent = make_agent(
        tmp_path,
        {**steering, "keep_kinds": keep_kinds},
        "cat lib/a.py",
        write,
        SUBMIT,
        SUBMIT,
        max_interventions=1,
    )
    agent.run("task")
    assert ("patch" in [r["planned_symbol"] for r in interventions(agent)]) != kept
    assert (tmp_path / "patch.txt").exists() == kept
    commands = [m.get("extra", {}).get("actions", [{}])[0].get("command") for m in agent.messages]
    surprisal = agent.messages[commands.index(write)]["extra"]["surprisal"]
    assert ("rolled_back" in surprisal, surprisal.get("executed", {}).get("kept", False)) == (not kept, kept)
    assert agent.trigger.info["keep_kinds"] == keep_kinds


@pytest.mark.parametrize(
    ("judge", "target_history", "fired", "history"),
    [
        (True, False, ["nav", "nav"], ["read", "execute", "edit", "test"]),
        (False, True, ["nav", "edit"], ["read", "execute", "edit", "NOVEL", "read", "test"]),
        (False, False, ["nav", "edit"], ["read", "execute", "NOVEL", "test"]),
    ],
)
def test_inject_answer_and_target_history(tmp_path, steering, judge, target_history, fired, history):
    """execute -> nav fires (target edit); the answer is nav again: judged it fires again, else it runs."""
    agent = make_agent(
        tmp_path,
        {**steering, "judge_inject_answer": judge, "inject_target_history": target_history},
        "cat lib/a.py",
        "python repro.py",
        "ls lib",
        "ls lib",
        "sed -i s/b/c/ b.py",
        "python -m pytest",
        SUBMIT,
        max_interventions=2,
    )
    agent.run("task")
    records = interventions(agent)
    assert [r["planned_symbol"] for r in records] == fired
    assert ("history_added" in records[0]) == target_history
    answer = [m for m in agent.messages if m.get("role") == "assistant"][3]["extra"]["surprisal"]
    assert (answer["planned"].get("answers_inject", False), answer["planned"]["fires"]) == (not judge, judge)
    assert ("executed" in answer) != judge and answer["planned"]["value"] == 7
    assert [agent.trigger.reference.symbols.get(c, "NOVEL") for c in agent.trigger.history] == history
