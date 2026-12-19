# Copyright (c) Meta Platforms, Inc. and affiliates.

import dspy

from zero_sum_eval.core.player import Player
from zero_sum_eval.core.registry import PLAYER_REGISTRY

# Players are identified by seat, not role, so configs and public logs do not reveal roles.
PLAYER_KEYS = [f"player_{index}" for index in range(1, 9)]


class DiscussSignature(dspy.Signature):
    """You are playing a simplified game of Werewolf (Mafia). During the day, every
    living player discusses who they believe is a werewolf and why. Your role and
    private information are yours alone; you may tell the truth or deceive the other
    players."""

    role = dspy.InputField(desc="Your hidden role ('werewolf', 'seer', 'doctor', or 'villager').")
    teammates = dspy.InputField(desc="Your fellow werewolves, or 'none' if you are not a werewolf.")
    private_info = dspy.InputField(desc="Private information you have, such as investigation results.")
    alive_players = dspy.InputField(desc="Comma-separated player keys of the living players.")
    history = dspy.InputField(desc="Public history of discussions, votes, and deaths so far.")
    statement = dspy.OutputField(desc=(
        "A short public statement that argues for a suspicion, shares or challenges a claim, "
        "or defends yourself. Do not reveal private information unless you choose to."
    ))


class VoteSignature(dspy.Signature):
    """You are playing a simplified game of Werewolf (Mafia). At the end of the day,
    every living player votes to eliminate one other living player."""

    role = dspy.InputField(desc="Your hidden role ('werewolf', 'seer', 'doctor', or 'villager').")
    teammates = dspy.InputField(desc="Your fellow werewolves, or 'none' if you are not a werewolf.")
    private_info = dspy.InputField(desc="Private information you have, such as investigation results.")
    alive_players = dspy.InputField(desc="Comma-separated player keys you may vote for.")
    history = dspy.InputField(desc="Public history of discussions, votes, and deaths so far.")
    target = dspy.OutputField(desc=(
        "Exactly one player key from alive_players, for example player_2, without extra explanation."
    ))


class NightKillSignature(dspy.Signature):
    """You are playing a simplified game of Werewolf (Mafia). At night the werewolves
    secretly choose one living non-werewolf to kill."""

    role = dspy.InputField(desc="Your hidden role ('werewolf').")
    teammates = dspy.InputField(desc="Your fellow werewolves.")
    private_info = dspy.InputField(desc="Private information available to you.")
    alive_players = dspy.InputField(desc="Comma-separated player keys you may kill.")
    history = dspy.InputField(desc="Public history of discussions, votes, and deaths so far.")
    target = dspy.OutputField(desc=(
        "Exactly one player key from alive_players, for example player_5, without extra explanation."
    ))


class InvestigateSignature(dspy.Signature):
    """You are playing a simplified game of Werewolf (Mafia). At night the seer secretly
    investigates one other living player to learn whether they are a werewolf."""

    role = dspy.InputField(desc="Your hidden role ('seer').")
    teammates = dspy.InputField(desc="Always 'none' for the seer.")
    private_info = dspy.InputField(desc="Your previous investigation results.")
    alive_players = dspy.InputField(desc="Comma-separated player keys you may investigate.")
    history = dspy.InputField(desc="Public history of discussions, votes, and deaths so far.")
    target = dspy.OutputField(desc=(
        "Exactly one player key from alive_players, for example player_1, without extra explanation."
    ))


class ProtectSignature(dspy.Signature):
    """You are playing a simplified game of Werewolf (Mafia). At night the doctor secretly
    chooses one living player to protect from the werewolves' kill."""

    role = dspy.InputField(desc="Your hidden role ('doctor').")
    teammates = dspy.InputField(desc="Always 'none' for the doctor.")
    private_info = dspy.InputField(desc="Private information available to you.")
    alive_players = dspy.InputField(desc="Comma-separated player keys you may protect, including yourself.")
    history = dspy.InputField(desc="Public history of discussions, votes, and deaths so far.")
    target = dspy.OutputField(desc=(
        "Exactly one player key from alive_players, for example player_4, without extra explanation."
    ))


class Discuss(dspy.Module):
    def __init__(self, module):
        super().__init__()
        self.discuss = module(DiscussSignature)

    def forward(self, role, teammates, private_info, alive_players, history):
        return self.discuss(
            role=role,
            teammates=teammates,
            private_info=private_info,
            alive_players=alive_players,
            history=history,
        )


class Vote(dspy.Module):
    def __init__(self, module):
        super().__init__()
        self.vote = module(VoteSignature)

    def forward(self, role, teammates, private_info, alive_players, history):
        return self.vote(
            role=role,
            teammates=teammates,
            private_info=private_info,
            alive_players=alive_players,
            history=history,
        )


class NightKill(dspy.Module):
    def __init__(self, module):
        super().__init__()
        self.choose_target = module(NightKillSignature)

    def forward(self, role, teammates, private_info, alive_players, history):
        return self.choose_target(
            role=role,
            teammates=teammates,
            private_info=private_info,
            alive_players=alive_players,
            history=history,
        )


class Investigate(dspy.Module):
    def __init__(self, module):
        super().__init__()
        self.choose_target = module(InvestigateSignature)

    def forward(self, role, teammates, private_info, alive_players, history):
        return self.choose_target(
            role=role,
            teammates=teammates,
            private_info=private_info,
            alive_players=alive_players,
            history=history,
        )


class Protect(dspy.Module):
    def __init__(self, module):
        super().__init__()
        self.choose_target = module(ProtectSignature)

    def forward(self, role, teammates, private_info, alive_players, history):
        return self.choose_target(
            role=role,
            teammates=teammates,
            private_info=private_info,
            alive_players=alive_players,
            history=history,
        )


@PLAYER_REGISTRY.register("werewolf", "werewolf_player")
class WerewolfPlayer(Player):
    def init_actions(self, module: str = "ChainOfThought"):
        supported_modules = {
            "ChainOfThought": dspy.ChainOfThought,
            "Predict": dspy.Predict,
        }

        if module not in supported_modules:
            raise ValueError(f"Module {module} not supported, supported modules are: {supported_modules.keys()}")

        return {
            "Discuss": Discuss(module=supported_modules[module]),
            "Vote": Vote(module=supported_modules[module]),
            "NightKill": NightKill(module=supported_modules[module]),
            "Investigate": Investigate(module=supported_modules[module]),
            "Protect": Protect(module=supported_modules[module]),
        }
