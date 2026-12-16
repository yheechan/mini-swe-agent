"""Assigning units to the reference's clusters, as sfg_constructor assigned the study's test runs: the one-hot of
the symbol over the reference's command list, then the embedding; the most similar centre above the assignment
threshold, or NOVEL (-1)."""

from minisweagent.intervention.triggers.surprisal.embedding import FastTextEmbedder
from minisweagent.intervention.triggers.surprisal.reference import Reference
from minisweagent.intervention.triggers.surprisal.units import Unit
from minisweagent.modules.sfg_constructor.src.construct import assign_to_clusters
from minisweagent.modules.sfg_constructor.src.trajectories import Step, with_action_onehot


class ClusterAssigner:
    def __init__(self, reference: Reference, embedder: FastTextEmbedder):
        self.reference = reference
        self.embedder = embedder

    def assign(self, units: list[Unit]) -> list[tuple[int, float]]:
        """(cluster, similarity) per unit."""
        if not units:
            return []
        steps = [
            Step(step_id="", index=0, text=unit.text, phase="", vector=vector, action=unit.symbol)
            for unit, vector in zip(units, self.embedder.embed([unit.text for unit in units]))
        ]
        vectors = [step.vector for step in with_action_onehot(steps, self.reference.command_list)]
        return assign_to_clusters(self.reference.clusterer, vectors)
