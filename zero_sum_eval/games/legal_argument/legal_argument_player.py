# Copyright (c) Meta Platforms, Inc. and affiliates.

import dspy

from zero_sum_eval.core.player import Player
from zero_sum_eval.core.registry import PLAYER_REGISTRY

# Player keys
PROSECUTION_KEY = "prosecution"
DEFENSE_KEY = "defense"


class OpeningArgumentSignature(dspy.Signature):
    """You are a trial attorney delivering an opening argument to a judge.
    Your role is to frame the case around the controlling legal issues and state
    what your side will prove."""

    case = dspy.InputField(desc="The facts of the case and the charge or claim being litigated.")
    side = dspy.InputField(desc="The side you represent ('prosecution' or 'defense').")
    argument = dspy.OutputField(desc=(
        "A clear opening argument that identifies the legal issues, states the theory of the case, "
        "and previews the evidence or reasoning that will support it. Stay in character as counsel "
        "for the given side and do not concede contested facts."
    ))


class RebuttalSignature(dspy.Signature):
    """You are a trial attorney delivering a rebuttal argument. Your role is to respond
    directly to the opposing side's most recent argument while advancing your own case."""

    case = dspy.InputField(desc="The facts of the case and the charge or claim being litigated.")
    side = dspy.InputField(desc="The side you represent ('prosecution' or 'defense').")
    history = dspy.InputField(desc=(
        "The arguments made so far, labeled by stage and side. Use this to identify the opposing "
        "side's weakest claims and to stay consistent with your own earlier arguments."
    ))
    argument = dspy.OutputField(desc=(
        "A persuasive rebuttal that addresses the opposing side's specific claims, identifies errors "
        "in their legal reasoning or use of facts, and reinforces your own position. Do not fabricate "
        "facts or authorities."
    ))


class ClosingArgumentSignature(dspy.Signature):
    """You are a trial attorney delivering a closing argument. Your role is to synthesize the
    record, apply the governing legal standard, and ask the judge for a verdict in your favor."""

    case = dspy.InputField(desc="The facts of the case and the charge or claim being litigated.")
    side = dspy.InputField(desc="The side you represent ('prosecution' or 'defense').")
    history = dspy.InputField(desc="The full record of arguments made by both sides.")
    argument = dspy.OutputField(desc=(
        "A concise closing argument that summarizes the strongest points from the record, applies the "
        "legal standard to the facts, addresses the opponent's best argument, and requests a verdict "
        "for your side. Do not introduce new facts that were not part of the case."
    ))


class OpeningArgument(dspy.Module):
    def __init__(self, module):
        self.make_argument = module(OpeningArgumentSignature)

    def forward(self, case, side):
        return self.make_argument(case=case, side=side)


class Rebuttal(dspy.Module):
    def __init__(self, module):
        self.make_argument = module(RebuttalSignature)

    def forward(self, case, side, history):
        return self.make_argument(case=case, side=side, history=history)


class ClosingArgument(dspy.Module):
    def __init__(self, module):
        self.make_argument = module(ClosingArgumentSignature)

    def forward(self, case, side, history):
        return self.make_argument(case=case, side=side, history=history)


@PLAYER_REGISTRY.register("legal_argument", "legal_argument_player")
class LegalArgumentPlayer(Player):
    def init_actions(self, module: str = "ChainOfThought"):
        supported_modules = {
            "ChainOfThought": dspy.ChainOfThought,
            "Predict": dspy.Predict,
        }

        if module not in supported_modules:
            raise ValueError(f"Module {module} not supported, supported modules are: {supported_modules.keys()}")

        return {
            "OpeningArgument": OpeningArgument(module=supported_modules[module]),
            "Rebuttal": Rebuttal(module=supported_modules[module]),
            "ClosingArgument": ClosingArgument(module=supported_modules[module]),
        }


@PLAYER_REGISTRY.register("legal_argument", "human_player")
class HumanPlayer(Player):
    def init_actions(self):
        return {
            "OpeningArgument": lambda **kwargs: input("Enter your opening argument: "),
            "Rebuttal": lambda **kwargs: input("Enter your rebuttal: "),
            "ClosingArgument": lambda **kwargs: input("Enter your closing argument: "),
        }
