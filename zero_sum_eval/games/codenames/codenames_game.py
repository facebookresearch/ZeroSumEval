# Copyright (c) Meta Platforms, Inc. and affiliates.

from enum import Enum
import random
from typing import Dict, List, Optional, Tuple

from zero_sum_eval.core.game_state import GameState, InvalidMoveError, PlayerDefinition
from zero_sum_eval.core.player import Move
from zero_sum_eval.core.registry import GAME_REGISTRY
from zero_sum_eval.games.codenames.codenames_player import (
    GUESSER_KEY,
    SPYMASTER_KEY,
    GuesserPlayer,
    SpymasterPlayer,
    is_clue_word_conflicting,
    parse_clue_text,
)
from zero_sum_eval.games.codenames.word_bank import DEFAULT_WORD_BANK
from zero_sum_eval.utils.types import Action


class CardRole(str, Enum):
    TARGET = "target"
    NEUTRAL = "neutral"
    ASSASSIN = "assassin"


class TurnPhase(str, Enum):
    CLUE = "clue"
    GUESS = "guess"
    FINISHED = "finished"


@GAME_REGISTRY.register("codenames")
class CodenamesGame(GameState):
    """
    Simplified cooperative Codenames game environment.

    A Spymaster gives one-word clues with a target count so the Guesser can identify
    all target words within max_turns without revealing the assassin word.
    """

    def __init__(
        self,
        board_size: int = 16,
        num_targets: int = 8,
        max_turns: int = 6,
        allow_bonus_guess: bool = True,
        words: Optional[List[str]] = None,
        roles: Optional[Dict[str, str]] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> None:
        if max_turns < 1:
            raise ValueError(f"max_turns must be at least 1, got {max_turns}.")

        board = self._build_board(
            board_size=board_size,
            num_targets=num_targets,
            words=words,
            roles=roles,
            seed=seed,
        )

        super().__init__(**kwargs)

        self.board: Dict[str, CardRole] = board
        self.board_size: int = len(self.board)
        self.num_targets: int = sum(
            1 for role in self.board.values() if role == CardRole.TARGET
        )
        self.max_turns: int = max_turns
        self.allow_bonus_guess: bool = allow_bonus_guess

        self.revealed: Dict[str, bool] = {word: False for word in self.board}
        self.phase: TurnPhase = TurnPhase.CLUE
        self.current_clue: Optional[Tuple[str, int]] = None
        self.guesses_remaining: int = 0
        self.guesses_made_this_turn: int = 0
        self.turns_used: int = 0
        self.assassin_hit: bool = False
        self.history: List[Dict] = []
        self.message: str = f"{SPYMASTER_KEY} to give a clue."

    @staticmethod
    def _build_board(
        board_size: int,
        num_targets: int,
        words: Optional[List[str]],
        roles: Optional[Dict[str, str]],
        seed: Optional[int],
    ) -> Dict[str, CardRole]:
        if roles is not None:
            normalized_board: Dict[str, CardRole] = {}
            for raw_word, raw_role in roles.items():
                word = raw_word.strip().upper()
                if not word or not word.isalpha():
                    raise ValueError(f"Invalid board word '{raw_word}'.")
                if word in normalized_board:
                    raise ValueError(f"Duplicate board word '{word}'.")
                try:
                    role = (
                        raw_role
                        if isinstance(raw_role, CardRole)
                        else CardRole(str(raw_role).strip().lower())
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid card role '{raw_role}' for word '{word}'."
                    ) from exc
                normalized_board[word] = role

            if words is not None:
                normalized_words = [w.strip().upper() for w in words]
                if set(normalized_words) != set(normalized_board.keys()):
                    raise ValueError("Provided words must match provided roles keys.")

            if len(normalized_board) < 3:
                raise ValueError(
                    f"board_size must be at least 3, got {len(normalized_board)}."
                )
            target_count = sum(
                1 for r in normalized_board.values() if r == CardRole.TARGET
            )
            assassin_count = sum(
                1 for r in normalized_board.values() if r == CardRole.ASSASSIN
            )
            if assassin_count != 1:
                raise ValueError(
                    f"Board must contain exactly 1 assassin word, got {assassin_count}."
                )
            if not (1 <= target_count <= len(normalized_board) - 2):
                raise ValueError(
                    f"num_targets must be between 1 and {len(normalized_board) - 2}, got {target_count}."
                )
            return normalized_board

        if board_size < 3:
            raise ValueError(f"board_size must be at least 3, got {board_size}.")
        if not (1 <= num_targets <= board_size - 2):
            raise ValueError(
                f"num_targets must be between 1 and {board_size - 2}, got {num_targets}."
            )

        if words is not None:
            pool = [w.strip().upper() for w in words]
            if any(not w or not w.isalpha() for w in pool):
                raise ValueError("All board words must be non-empty alphabetic strings.")
            if len(set(pool)) != len(pool):
                raise ValueError("Board words must be unique.")
        else:
            pool = list(DEFAULT_WORD_BANK)

        if len(pool) < board_size:
            raise ValueError(
                f"Word pool size ({len(pool)}) is smaller than board_size ({board_size})."
            )

        rng = random.Random(seed)
        selected_words = rng.sample(pool, board_size)
        role_assignments = (
            [CardRole.TARGET] * num_targets
            + [CardRole.ASSASSIN]
            + [CardRole.NEUTRAL] * (board_size - num_targets - 1)
        )
        rng.shuffle(role_assignments)
        return dict(zip(selected_words, role_assignments))

    def _unrevealed_words(self) -> List[str]:
        return [word for word, is_rev in self.revealed.items() if not is_rev]

    def _remaining_words_by_role(self, role: CardRole) -> List[str]:
        return [
            word
            for word, card_role in self.board.items()
            if card_role == role and not self.revealed[word]
        ]

    def _revealed_words_map(self) -> Dict[str, str]:
        return {
            word: self.board[word].value
            for word, is_rev in self.revealed.items()
            if is_rev
        }

    def _end_turn(self, reason: str) -> None:
        self.turns_used += 1
        self.current_clue = None
        self.guesses_remaining = 0
        self.guesses_made_this_turn = 0
        if self.turns_used >= self.max_turns:
            self.phase = TurnPhase.FINISHED
            self.message = f"{reason} Maximum turns reached ({self.turns_used}/{self.max_turns})."
        else:
            self.phase = TurnPhase.CLUE
            self.message = f"{reason} {SPYMASTER_KEY} to give a clue."

    def _format_history(self) -> str:
        if not self.history:
            return "None"
        lines = []
        for entry in self.history:
            if entry["action"] == "GiveClue":
                lines.append(
                    f"Turn {entry['turn']} - {SPYMASTER_KEY}: {entry['clue_word']} {entry['clue_count']}"
                )
            else:
                lines.append(
                    f"Turn {entry['turn']} - {GUESSER_KEY}: {entry['guess']} ({entry['outcome']})"
                )
        return "\n".join(lines)

    def update_game(self, move: Move) -> None:
        if self.phase == TurnPhase.FINISHED:
            raise InvalidMoveError("Game is already finished.")

        if self.phase == TurnPhase.CLUE:
            self._handle_clue_move(move)
        elif self.phase == TurnPhase.GUESS:
            self._handle_guess_move(move)

    def _handle_clue_move(self, move: Move) -> None:
        try:
            word, count = parse_clue_text(move.value)
        except ValueError as exc:
            raise InvalidMoveError(str(exc)) from exc

        remaining_targets = self._remaining_words_by_role(CardRole.TARGET)
        if count > len(remaining_targets):
            raise InvalidMoveError(
                f"Clue count {count} exceeds remaining targets ({len(remaining_targets)})."
            )

        unrevealed = self._unrevealed_words()
        if is_clue_word_conflicting(word, unrevealed):
            raise InvalidMoveError(
                f"Clue word '{word}' cannot match or overlap with an unrevealed board word."
            )

        self.current_clue = (word, count)
        self.guesses_remaining = count + 1 if self.allow_bonus_guess else count
        self.guesses_made_this_turn = 0
        self.phase = TurnPhase.GUESS
        self.history.append(
            {
                "turn": self.turns_used + 1,
                "player": SPYMASTER_KEY,
                "action": "GiveClue",
                "clue_word": word,
                "clue_count": count,
            }
        )
        self.message = (
            f"{GUESSER_KEY} to guess for clue '{word} {count}' "
            f"({self.guesses_remaining} guesses remaining)."
        )

    def _handle_guess_move(self, move: Move) -> None:
        if not isinstance(move.value, str) or not move.value.strip():
            raise InvalidMoveError("Guess must be a non-empty word or 'PASS'.")

        guess = move.value.strip().upper()
        if guess == "PASS":
            if self.guesses_made_this_turn == 0:
                raise InvalidMoveError("Must make at least one guess before passing.")
            self.history.append(
                {
                    "turn": self.turns_used + 1,
                    "player": GUESSER_KEY,
                    "action": "MakeGuess",
                    "guess": "PASS",
                    "outcome": "pass",
                }
            )
            self._end_turn("Guesser passed.")
            return

        if guess not in self.board:
            raise InvalidMoveError(f"Word '{guess}' is not on the board.")
        if self.revealed[guess]:
            raise InvalidMoveError(f"Word '{guess}' has already been revealed.")

        self.revealed[guess] = True
        self.guesses_made_this_turn += 1
        self.guesses_remaining -= 1
        role = self.board[guess]

        self.history.append(
            {
                "turn": self.turns_used + 1,
                "player": GUESSER_KEY,
                "action": "MakeGuess",
                "guess": guess,
                "outcome": role.value,
            }
        )

        if role == CardRole.ASSASSIN:
            self.assassin_hit = True
            self.current_clue = None
            self.guesses_remaining = 0
            self.phase = TurnPhase.FINISHED
            self.message = f"Assassin word '{guess}' revealed! Team loses."
        elif role == CardRole.TARGET:
            if not self._remaining_words_by_role(CardRole.TARGET):
                self.current_clue = None
                self.guesses_remaining = 0
                self.phase = TurnPhase.FINISHED
                self.message = "All target words revealed! Team wins."
            elif self.guesses_remaining == 0:
                self._end_turn(f"Target word '{guess}' revealed. Out of guesses.")
            else:
                self.message = (
                    f"Target word '{guess}' revealed! "
                    f"{self.guesses_remaining} guesses remaining."
                )
        elif role == CardRole.NEUTRAL:
            self._end_turn(f"Neutral word '{guess}' revealed.")

    def get_scores(self) -> Dict[str, float]:
        if self.assassin_hit:
            score = 0.0
        else:
            found_targets = sum(
                1
                for word, role in self.board.items()
                if role == CardRole.TARGET and self.revealed[word]
            )
            if found_targets == self.num_targets:
                score = 1.0
            else:
                score = round(found_targets / self.num_targets, 4)
        return {SPYMASTER_KEY: score, GUESSER_KEY: score}

    def is_over(self) -> bool:
        return self.phase == TurnPhase.FINISHED

    def get_next_action(self) -> Action:
        turns_remaining = max(0, self.max_turns - self.turns_used)
        revealed_words = self._revealed_words_map()
        history_str = self._format_history()

        if self.phase == TurnPhase.GUESS:
            clue_str = (
                f"{self.current_clue[0]} {self.current_clue[1]}"
                if self.current_clue is not None
                else ""
            )
            inputs = {
                "unrevealed_words": self._unrevealed_words(),
                "revealed_words": revealed_words,
                "current_clue": clue_str,
                "guesses_remaining": self.guesses_remaining,
                "history": history_str,
                "turns_remaining": turns_remaining,
            }
            return Action(name="MakeGuess", player_key=GUESSER_KEY, inputs=inputs)

        assassin_word = next(
            word for word, role in self.board.items() if role == CardRole.ASSASSIN
        )
        inputs = {
            "remaining_targets": self._remaining_words_by_role(CardRole.TARGET),
            "remaining_neutrals": self._remaining_words_by_role(CardRole.NEUTRAL),
            "assassin_word": assassin_word,
            "revealed_words": revealed_words,
            "history": history_str,
            "turns_remaining": turns_remaining,
        }
        return Action(name="GiveClue", player_key=SPYMASTER_KEY, inputs=inputs)

    @classmethod
    def player_definitions(cls) -> List[PlayerDefinition]:
        return [
            PlayerDefinition(
                player_key=SPYMASTER_KEY,
                actions=["GiveClue"],
                default_player_class=SpymasterPlayer,
            ),
            PlayerDefinition(
                player_key=GUESSER_KEY,
                actions=["MakeGuess"],
                default_player_class=GuesserPlayer,
            ),
        ]

    def display(self) -> str:
        clue_str = (
            f"{self.current_clue[0]} {self.current_clue[1]}"
            if self.current_clue is not None
            else "None"
        )
        unrevealed = ", ".join(self._unrevealed_words()) or "None"
        revealed_map = self._revealed_words_map()
        revealed = (
            ", ".join(f"{word} ({role})" for word, role in revealed_map.items())
            or "None"
        )
        lines = [
            f"Phase: {self.phase.value}",
            f"Status: {self.message}",
            f"Turns: {self.turns_used}/{self.max_turns}",
            f"Current Clue: {clue_str} (guesses remaining: {self.guesses_remaining})",
            f"Unrevealed Words: {unrevealed}",
            f"Revealed Words: {revealed}",
            f"Scores: {self.get_scores()}",
        ]
        return "\n".join(lines)

    def export(self) -> Dict:
        return {
            "board": {word: role.value for word, role in self.board.items()},
            "revealed": dict(self.revealed),
            "phase": self.phase.value,
            "current_clue": list(self.current_clue)
            if self.current_clue is not None
            else None,
            "guesses_remaining": self.guesses_remaining,
            "turns_used": self.turns_used,
            "max_turns": self.max_turns,
            "assassin_hit": self.assassin_hit,
            "history": list(self.history),
            "scores": self.get_scores(),
            "message": self.message,
        }
