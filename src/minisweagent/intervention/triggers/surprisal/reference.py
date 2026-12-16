"""The reference an instance is scored against: its subject's reference of the fold that holds the instance out.

Built by sfg_constructor from the strong model's resolved runs; each fold directory has the clusterer (pickle), the
graph (GML) and the command list the one-hot is over.
"""

import json
import pickle
from functools import cache
from pathlib import Path

import networkx as nx
import numpy as np

from minisweagent.modules.sfg_constructor.src.evaluation import subject_of
from minisweagent.modules.sfg_constructor.src.trajectories import load_command_list

#: the symbol of the one-hot's last slot: an action the command list does not have
UNKNOWN = "<unknown>"


class _Unpickler(pickle.Unpickler):
    """The pickles name sfg_constructor's package as agent_trajectory imports it, `src`."""

    def find_class(self, module: str, name: str):
        if module == "src" or module.startswith("src."):
            module = f"minisweagent.modules.sfg_constructor.{module}"
        return super().find_class(module, name)


def locate(split: Path, instance_id: str) -> str:
    """`<subject>/fold_<k>`: the reference that holds the instance out, from the split manifest."""
    return f"{subject_of(instance_id)}/fold_{json.loads(split.read_text())['assignment'][instance_id]}"


class Reference:
    def __init__(self, directory: Path):
        name = directory.name
        self.directory = directory
        self.config = json.loads((directory / "exp_configs.json").read_text())
        self.clusterer = _Unpickler((directory / f"{name}.reference_cluster.pkl").open("rb")).load()
        self.graph = nx.read_gml(directory / f"{name}.reference_graph.gml")
        self.command_list = load_command_list(directory / f"{name}.command_list.json")
        names = [*self.command_list, UNKNOWN]
        self.symbols = {
            k: names[int(np.argmax(center[: len(names)]))] for k, center in enumerate(self.clusterer.cluster_centers)
        }
        self.sizes = {int(n): int(d.get("size", 1)) for n, d in self.graph.nodes(data=True)}

    @property
    def sequences(self) -> list[list[int]]:
        """Each reference run's clusters in order, cut where a unit has no cluster, as the graph's edges are."""
        sequences = []
        for steps in self.clusterer.trajectories.values():
            sequences.append([])
            for step in steps:
                if (cluster := self.clusterer.step_to_cluster.get(step["step_id"])) is None:
                    sequences.append([])
                else:
                    sequences[-1].append(cluster)
        return [s for s in sequences if s]

    @classmethod
    @cache
    def load(cls, directory: Path) -> "Reference":
        """One instance per directory, shared by the runs of a batch."""
        return cls(directory)
