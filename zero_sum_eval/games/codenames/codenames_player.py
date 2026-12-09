# Copyright (c) Meta Platforms, Inc. and affiliates.

from typing import Iterable, List, Tuple
import dspy
from zero_sum_eval.core.player import Player
from zero_sum_eval.core.registry import METRIC_REGISTRY, PLAYER_REGISTRY

SPYMASTER_KEY = "spymaster"
GUESSER_KEY = "guesser"


def _normalize_word_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [w.strip().upper() for w in value.split(",") if w.strip()]
    return [str(w).strip().upper() for w in value if str(w).strip()]


def parse_clue_text(raw_clue: str) -> Tuple[str, int]:
    """Parse and validate clue format '<WORD> <COUNT>'."""
    if not isinstance(raw_clue, str):
        raise ValueError("Clue must be a string in '<WORD> <COUNT>' format.")
    tokens = raw_clue.strip().split()
    if len(tokens) != 2:
        raise ValueError(
            f"Clue '{raw_clue}' must have exactly two tokens: '<WORD> <COUNT>'."
        )
    word, count_str = tokens[0].upper(), tokens[1]
    if not word.isalpha():
        raise ValueError(f"Clue word '{word}' must contain only alphabetic letters.")
    try:
        count = int(count_str)
    except ValueError as exc:
        raise ValueError(f"Clue count '{count_str}' must be an integer.") from exc
    if count < 1:
        raise ValueError(f"Clue count must be at least 1, got {count}.")
    return word, count


def is_clue_word_conflicting(clue_word: str, unrevealed_words: Iterable[str]) -> bool:
    """Return True if clue_word equals, contains, or is contained by any unrevealed board word."""
    normalized = clue_word.upper()
    for board_word in unrevealed_words:
        candidate = board_word.upper()
        if normalized == candidate or normalized in candidate or candidate in normalized:
            return True
    return False


@METRIC_REGISTRY.register("codenames_clue_validation_metric")
def codenames_clue_validation_metric(example, prediction, trace=None) -> int:
    """Validate that a spymaster clue follows format, count, and board-word rules."""
    raw_clue = getattr(prediction, "clue", "")
    try:
        word, count = parse_clue_text(raw_clue)
    except ValueError:
        return 0

    targets = _normalize_word_list(getattr(example, "remaining_targets", None))
    neutrals = _normalize_word_list(getattr(example, "remaining_neutrals", None))
    assassin = _normalize_word_list(getattr(example, "assassin_word", None))

    if targets and count > len(targets):
        return 0

    unrevealed = targets + neutrals + assassin
    if unrevealed and is_clue_word_conflicting(word, unrevealed):
        return 0

    return 1


@METRIC_REGISTRY.register("codenames_guess_validation_metric")
def codenames_guess_validation_metric(example, prediction, trace=None) -> int:
    """Validate that a guesser move is PASS or an unrevealed board word."""
    raw_guess = getattr(prediction, "guess", "")
    if not isinstance(raw_guess, str) or not raw_guess.strip():
        return 0
    guess = raw_guess.strip().upper()
    if guess == "PASS":
        return 1
    unrevealed = set(_normalize_word_list(getattr(example, "unrevealed_words", None)))
    if not unrevealed:
        return 1 if guess.isalpha() else 0
    return 1 if guess in unrevealed else 0


class GiveClue(dspy.Signature):
    """Give a one-word clue and count to help your teammate identify target words while avoiding neutral words and the assassin."""

    remaining_targets = dspy.InputField(desc="Unrevealed target words your teammate must guess.")
    remaining_neutrals = dspy.InputField(desc="Unrevealed neutral words that end the turn if guessed.")
    assassin_word = dspy.InputField(desc="The assassin word that immediately loses the game if guessed.")
    revealed_words = dspy.InputField(desc="Words already revealed and their roles.")
    history = dspy.InputField(desc="Previous clues and guesses.")
    turns_remaining = dspy.InputField(desc="Number of turns remaining.")
    clue = dspy.OutputField(desc="A single alphabetic clue word and integer count in the format '<WORD> <COUNT>'.")


class MakeGuess(dspy.Signature):
    """Select an unrevealed board word matching the spymaster's clue, or output PASS after at least one guess."""

    unrevealed_words = dspy.InputField(desc="List of unrevealed words on the board.")
    revealed_words = dspy.InputField(desc="Words already revealed and their roles.")
    current_clue = dspy.InputField(desc="The current clue in '<WORD> <COUNT>' format.")
    guesses_remaining = dspy.InputField(desc="Number of guesses remaining this turn.")
    history = dspy.InputField(desc="Previous clues and guesses.")
    turns_remaining = dspy.InputField(desc="Number of turns remaining.")
    guess = dspy.OutputField(desc="A single unrevealed word from the board, or PASS.")


class SpymasterModule(dspy.Module):
    def __init__(self, module):
        super().__init__()
        self.give_clue = module(GiveClue)

    def forward(
        self,
        remaining_targets,
        remaining_neutrals,
        assassin_word,
        revealed_words,
        history,
        turns_remaining,
    ):
        return self.give_clue(
            remaining_targets=remaining_targets,
            remaining_neutrals=remaining_neutrals,
            assassin_word=assassin_word,
            revealed_words=revealed_words,
            history=history,
            turns_remaining=turns_remaining,
        )


class GuesserModule(dspy.Module):
    def __init__(self, module):
        super().__init__()
        self.make_guess = module(MakeGuess)

    def forward(
        self,
        unrevealed_words,
        revealed_words,
        current_clue,
        guesses_remaining,
        history,
        turns_remaining,
    ):
        return self.make_guess(
            unrevealed_words=unrevealed_words,
            revealed_words=revealed_words,
            current_clue=current_clue,
            guesses_remaining=guesses_remaining,
            history=history,
            turns_remaining=turns_remaining,
        )


@PLAYER_REGISTRY.register("codenames", "codenames_spymaster")
class SpymasterPlayer(Player):
    def init_actions(self, module: str = "ChainOfThought"):
        supported_modules = {
            "ChainOfThought": dspy.ChainOfThought,
            "Predict": dspy.Predict,
        }
        if module not in supported_modules:
            raise ValueError(
                f"Module {module} not supported, supported modules are: {supported_modules.keys()}"
            )
        return {"GiveClue": SpymasterModule(module=supported_modules[module])}


@PLAYER_REGISTRY.register("codenames", "codenames_guesser")
class GuesserPlayer(Player):
    def init_actions(self, module: str = "ChainOfThought"):
        supported_modules = {
            "ChainOfThought": dspy.ChainOfThought,
            "Predict": dspy.Predict,
        }
        if module not in supported_modules:
            raise ValueError(
                f"Module {module} not supported, supported modules are: {supported_modules.keys()}"
            )
        return {"MakeGuess": GuesserModule(module=supported_modules[module])}
