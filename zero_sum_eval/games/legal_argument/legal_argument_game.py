# Copyright (c) Meta Platforms, Inc. and affiliates.

import json
import random

from pathlib import Path
from typing import Dict, List, Optional, Union

import dspy

from zero_sum_eval.core.game_state import Action, GameState, PlayerDefinition
from zero_sum_eval.core.registry import GAME_REGISTRY, LM_REGISTRY
from zero_sum_eval.games.legal_argument.legal_argument_judge import LegalArgumentJudge, RubricWeights
from zero_sum_eval.games.legal_argument.legal_argument_player import (
    DEFENSE_KEY,
    LegalArgumentPlayer,
    PROSECUTION_KEY,
)
from zero_sum_eval.utils.types import InvalidMoveError, Move


DEFAULT_JUDGES = [
    {
        "name": "gpt-4o",
        "model": "openrouter/openai/gpt-4o",
    },
    {
        "name": "claude-3.5-sonnet",
        "model": "openrouter/anthropic/claude-3.5-sonnet-20240620",
    },
]


@GAME_REGISTRY.register("legal_argument")
class LegalArgumentGame(GameState):
    """
    This is a two-player game where the prosecution and the defense argue a fictional case
    before a panel of LLM judges. The side with the higher weighted score wins.
    """

    def __init__(
        self,
        rebuttal_rounds: int = 1,
        judges: Optional[List[Dict]] = None,
        rubric_weights: Dict = None,
        cases: Union[str, List[str]] = str(Path(__file__).parent / "cases.txt"),
        case: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        # CLI values can arrive as strings.
        try:
            rebuttal_rounds = int(rebuttal_rounds)
        except (TypeError, ValueError) as e:
            raise ValueError("rebuttal_rounds must be an integer") from e

        if rebuttal_rounds < 0:
            raise ValueError("rebuttal_rounds must be non-negative")

        if case:
            self.case = case
            self.cases = None
        else:
            self.cases = self._load_cases(cases)
            if not self.cases:
                raise ValueError("No cases available to sample from")
            self.case = random.choice(self.cases)

        if judges is None:
            judges = DEFAULT_JUDGES

        self.history = []
        self.rebuttal_rounds = rebuttal_rounds
        self.rubric_weights = RubricWeights(**rubric_weights) if rubric_weights else RubricWeights()
        self.judge_module = LegalArgumentJudge(weights=self.rubric_weights)

        self._init_judges(judges)

        self.evaluations = None
        self.weighted_scores = {PROSECUTION_KEY: 0.0, DEFENSE_KEY: 0.0}
        self.scores = {PROSECUTION_KEY: 0, DEFENSE_KEY: 0}
        self.verdict = None

    @staticmethod
    def _load_cases(cases: Union[str, List[str]]) -> List[str]:
        if isinstance(cases, str):
            with open(cases, "r") as f:
                return [line.strip() for line in f if line.strip() and not line.startswith("#")]
        return [case for case in cases if case]

    def _init_judges(self, judges: List[Dict]) -> None:
        if not judges:
            raise ValueError("At least one judge must be provided")

        self.llm_judges = []
        for lm in judges:
            lm_args = lm.get("args", {})
            if "type" not in lm:
                llm_model = dspy.LM(model=lm["model"], **lm_args)
            else:
                llm_model = LM_REGISTRY.build(lm["type"], **lm_args)
            self.llm_judges.append((lm.get("name", lm["model"]), llm_model))

    def _total_arguments(self) -> int:
        # Two opening arguments + two arguments per rebuttal round + two closing arguments
        return 2 + (2 * self.rebuttal_rounds) + 2

    def update_game(self, move: Move):
        if self.is_over():
            raise InvalidMoveError("The game is already over")

        if not isinstance(move.value, str) or not move.value.strip():
            raise InvalidMoveError("An argument cannot be empty")

        action = self.get_next_action()
        self.history.append(
            {
                "action": action.name,
                "side": action.player_key,
                "move": move.value,
            }
        )

        if len(self.history) == self._total_arguments():
            self.verdict = self.judge()

    def is_over(self) -> bool:
        return self.verdict is not None

    def get_scores(self) -> Dict[str, float]:
        if not self.is_over():
            return {PROSECUTION_KEY: 0, DEFENSE_KEY: 0}
        if self.verdict == "ProsecutionWin":
            return {PROSECUTION_KEY: 1, DEFENSE_KEY: 0}
        if self.verdict == "DefenseWin":
            return {PROSECUTION_KEY: 0, DEFENSE_KEY: 1}
        return {PROSECUTION_KEY: 0.5, DEFENSE_KEY: 0.5}

    def judge(self) -> str:
        prosecution_score, defense_score = 0.0, 0.0
        evaluations = {}

        for judge_index, (judge_name, llm_judge) in enumerate(self.llm_judges):
            judge_key = judge_name if judge_name not in evaluations else f"{judge_name}-{judge_index}"
            with dspy.context(lm=llm_judge):
                prosecution_evaluation = self.judge_module(
                    case=self.case,
                    history=self.history,
                    side=PROSECUTION_KEY,
                )
                defense_evaluation = self.judge_module(
                    case=self.case,
                    history=self.history,
                    side=DEFENSE_KEY,
                )

            prosecution_score += prosecution_evaluation.weighted_score
            defense_score += defense_evaluation.weighted_score

            evaluations[judge_key] = {
                PROSECUTION_KEY: _as_dict(prosecution_evaluation),
                DEFENSE_KEY: _as_dict(defense_evaluation),
            }

        self.evaluations = evaluations
        self.weighted_scores = {
            PROSECUTION_KEY: float(prosecution_score),
            DEFENSE_KEY: float(defense_score),
        }

        if prosecution_score > defense_score:
            return "ProsecutionWin"
        if defense_score > prosecution_score:
            return "DefenseWin"
        return "Tie"

    def get_next_action(self) -> Action:
        index = len(self.history)
        side = PROSECUTION_KEY if index % 2 == 0 else DEFENSE_KEY

        if index < 2:
            action_name = "OpeningArgument"
            inputs = {"case": self.case, "side": side}
        elif index < 2 + (2 * self.rebuttal_rounds):
            action_name = "Rebuttal"
            inputs = {
                "case": self.case,
                "side": side,
                "history": self.formatted_move_history(),
            }
        else:
            action_name = "ClosingArgument"
            inputs = {
                "case": self.case,
                "side": side,
                "history": self.formatted_move_history(),
            }

        return Action(name=action_name, player_key=side, inputs=inputs)

    def formatted_move_history(self) -> str:
        formatted_history = ""
        for entry in self.history:
            formatted_history += f"==== {entry['action']} | {entry['side']} ===\n{entry['move']}\n\n"
        return formatted_history

    @classmethod
    def player_definitions(cls) -> List[PlayerDefinition]:
        actions = ["OpeningArgument", "Rebuttal", "ClosingArgument"]
        return [
            PlayerDefinition(
                player_key=PROSECUTION_KEY,
                actions=actions,
                default_player_class=LegalArgumentPlayer,
            ),
            PlayerDefinition(
                player_key=DEFENSE_KEY,
                actions=actions,
                default_player_class=LegalArgumentPlayer,
            ),
        ]

    def display(self) -> str:
        next_action = self.get_next_action()
        display_str = f"Action: {next_action.name}, Side: {next_action.player_key}"
        display_str += f"\nCase: {self.case}"
        display_str += f"\nHistory:\n{self.formatted_move_history()}"
        if self.is_over():
            display_str += "\n\nJudge Evaluations:"
            for judge_name, evaluation in self.evaluations.items():
                display_str += f"\n\nJudge: {judge_name}"
                display_str += f"\nProsecution: {json.dumps(evaluation[PROSECUTION_KEY], indent=4)}"
                display_str += f"\n\nDefense: {json.dumps(evaluation[DEFENSE_KEY], indent=4)}"
                display_str += "\n===================="
            display_str += "\nAggregated Scores:"
            display_str += f"\nProsecution: {self.weighted_scores[PROSECUTION_KEY]}"
            display_str += f"\nDefense: {self.weighted_scores[DEFENSE_KEY]}"
            display_str += f"\nFinal Verdict: {self.verdict}"
        return display_str

    def export(self):
        return {
            "case": self.case,
            "formatted_history": self.formatted_move_history(),
            "history": self.history,
            "verdict": self.verdict,
            "evaluations": self.evaluations,
            "weighted_scores": self.weighted_scores,
            "scores": self.get_scores(),
        }


def _as_dict(evaluation) -> Dict:
    if hasattr(evaluation, "toDict"):
        return evaluation.toDict()
    return dict(evaluation)
