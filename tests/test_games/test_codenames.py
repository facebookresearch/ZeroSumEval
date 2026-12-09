# Copyright (c) Meta Platforms, Inc. and affiliates.

import json
from types import SimpleNamespace
import pytest

from zero_sum_eval.core.game_state import InvalidMoveError
from zero_sum_eval.core.registry import (
    GAME_REGISTRY,
    METRIC_REGISTRY,
    PLAYER_REGISTRY,
)
from zero_sum_eval.games.codenames import (
    CardRole,
    CodenamesGame,
    GUESSER_KEY,
    GuesserPlayer,
    SPYMASTER_KEY,
    SpymasterPlayer,
    TurnPhase,
)
from zero_sum_eval.games.codenames.codenames_player import (
    codenames_clue_validation_metric,
    codenames_guess_validation_metric,
)
from zero_sum_eval.games.codenames.word_bank import DEFAULT_WORD_BANK


@pytest.fixture
def codenames_players(base_player_config):
    return {
        SPYMASTER_KEY: base_player_config(
            "spymaster_1",
            "codenames_spymaster",
            ["GiveClue"],
        ),
        GUESSER_KEY: base_player_config(
            "guesser_1",
            "codenames_guesser",
            ["MakeGuess"],
        ),
    }


@pytest.fixture
def fixed_roles():
    return {
        "APPLE": "target",
        "LEMON": "target",
        "PEARL": "target",
        "BRIDGE": "neutral",
        "TOWER": "neutral",
        "VOLCANO": "assassin",
    }


@pytest.fixture
def codenames_game(codenames_players, fixed_roles):
    return CodenamesGame(
        players=codenames_players,
        roles=fixed_roles,
        max_turns=3,
        allow_bonus_guess=True,
    )


def test_word_bank_properties():
    assert len(DEFAULT_WORD_BANK) == 64
    assert len(set(DEFAULT_WORD_BANK)) == 64
    assert all(word.isupper() and word.isalpha() for word in DEFAULT_WORD_BANK)


def test_registry_registration():
    assert "codenames" in GAME_REGISTRY
    assert GAME_REGISTRY["codenames"] is CodenamesGame
    assert "codenames" in PLAYER_REGISTRY
    assert "codenames_spymaster" in PLAYER_REGISTRY["codenames"]
    assert "codenames_guesser" in PLAYER_REGISTRY["codenames"]
    assert "codenames_clue_validation_metric" in METRIC_REGISTRY
    assert "codenames_guess_validation_metric" in METRIC_REGISTRY


def test_player_definitions():
    defs = CodenamesGame.player_definitions()
    assert len(defs) == 2
    by_key = {d.player_key: d for d in defs}
    assert by_key[SPYMASTER_KEY].actions == ["GiveClue"]
    assert by_key[SPYMASTER_KEY].default_player_class is SpymasterPlayer
    assert by_key[GUESSER_KEY].actions == ["MakeGuess"]
    assert by_key[GUESSER_KEY].default_player_class is GuesserPlayer


def test_deterministic_seeded_initialization(codenames_players):
    game_a = CodenamesGame(
        players=codenames_players,
        board_size=12,
        num_targets=5,
        max_turns=4,
        seed=42,
    )
    game_b = CodenamesGame(
        players=codenames_players,
        board_size=12,
        num_targets=5,
        max_turns=4,
        seed=42,
    )
    assert game_a.board == game_b.board
    assert len(game_a.board) == 12
    assert sum(1 for r in game_a.board.values() if r == CardRole.TARGET) == 5
    assert sum(1 for r in game_a.board.values() if r == CardRole.ASSASSIN) == 1
    assert sum(1 for r in game_a.board.values() if r == CardRole.NEUTRAL) == 6


def test_invalid_initialization_params(codenames_players):
    with pytest.raises(ValueError):
        CodenamesGame(players=codenames_players, board_size=2, num_targets=1)
    with pytest.raises(ValueError):
        CodenamesGame(players=codenames_players, board_size=6, num_targets=0)
    with pytest.raises(ValueError):
        CodenamesGame(players=codenames_players, board_size=6, num_targets=5)
    with pytest.raises(ValueError):
        CodenamesGame(players=codenames_players, board_size=6, num_targets=2, max_turns=0)


def test_get_next_action_and_information_hiding(codenames_game, mock_move):
    clue_action = codenames_game.get_next_action()
    assert clue_action.name == "GiveClue"
    assert clue_action.player_key == SPYMASTER_KEY
    assert set(clue_action.inputs["remaining_targets"]) == {"APPLE", "LEMON", "PEARL"}
    assert set(clue_action.inputs["remaining_neutrals"]) == {"BRIDGE", "TOWER"}
    assert clue_action.inputs["assassin_word"] == "VOLCANO"
    assert clue_action.inputs["turns_remaining"] == 3

    codenames_game.update_game(mock_move("CITRUS 2"))

    guess_action = codenames_game.get_next_action()
    assert guess_action.name == "MakeGuess"
    assert guess_action.player_key == GUESSER_KEY
    assert "remaining_targets" not in guess_action.inputs
    assert "remaining_neutrals" not in guess_action.inputs
    assert "assassin_word" not in guess_action.inputs
    assert "board" not in guess_action.inputs
    assert set(guess_action.inputs["unrevealed_words"]) == {
        "APPLE",
        "LEMON",
        "PEARL",
        "BRIDGE",
        "TOWER",
        "VOLCANO",
    }
    assert guess_action.inputs["current_clue"] == "CITRUS 2"
    assert guess_action.inputs["guesses_remaining"] == 3


def test_invalid_clues(codenames_game, mock_move):
    for bad_clue in [
        "",
        "FRUIT",
        "FRUIT 1 2",
        "123 1",
        "FRUIT-Y 1",
        "FRUIT two",
        "FRUIT 0",
        "FRUIT -1",
        "FRUIT 4",  # exceeds 3 remaining targets
        "APPLE 1",  # exact board word
        "APP 1",  # substring of APPLE
        "APPLES 1",  # superstring of APPLE
        "volcano 1",  # case-insensitive match to assassin
    ]:
        with pytest.raises(InvalidMoveError):
            codenames_game.update_game(mock_move(bad_clue))
    assert codenames_game.phase == TurnPhase.CLUE


def test_invalid_guesses_and_pass_rules(codenames_game, mock_move):
    codenames_game.update_game(mock_move("FRUIT 2"))

    # PASS before making at least one guess is invalid
    with pytest.raises(InvalidMoveError):
        codenames_game.update_game(mock_move("PASS"))

    # Word not on board is invalid
    with pytest.raises(InvalidMoveError):
        codenames_game.update_game(mock_move("BANANA"))

    # Valid guess, then guessing same word again is invalid
    codenames_game.update_game(mock_move("apple"))
    with pytest.raises(InvalidMoveError):
        codenames_game.update_game(mock_move("APPLE"))

    # PASS after at least one guess ends the turn
    codenames_game.update_game(mock_move("PASS"))
    assert codenames_game.phase == TurnPhase.CLUE
    assert codenames_game.turns_used == 1
    assert codenames_game.current_clue is None
    assert codenames_game.get_scores() == {
        SPYMASTER_KEY: round(1 / 3, 4),
        GUESSER_KEY: round(1 / 3, 4),
    }


def test_bonus_guess_enabled_and_disabled(codenames_players, fixed_roles, mock_move):
    game_bonus = CodenamesGame(
        players=codenames_players,
        roles=fixed_roles,
        max_turns=3,
        allow_bonus_guess=True,
    )
    game_bonus.update_game(mock_move("FRUIT 1"))
    assert game_bonus.guesses_remaining == 2
    game_bonus.update_game(mock_move("APPLE"))
    assert game_bonus.phase == TurnPhase.GUESS
    assert game_bonus.guesses_remaining == 1
    game_bonus.update_game(mock_move("LEMON"))
    assert game_bonus.phase == TurnPhase.CLUE
    assert game_bonus.turns_used == 1

    game_no_bonus = CodenamesGame(
        players=codenames_players,
        roles=fixed_roles,
        max_turns=3,
        allow_bonus_guess=False,
    )
    game_no_bonus.update_game(mock_move("FRUIT 1"))
    assert game_no_bonus.guesses_remaining == 1
    game_no_bonus.update_game(mock_move("APPLE"))
    assert game_no_bonus.phase == TurnPhase.CLUE
    assert game_no_bonus.turns_used == 1


def test_neutral_guess_ends_turn_immediately(codenames_game, mock_move):
    codenames_game.update_game(mock_move("FRUIT 2"))
    codenames_game.update_game(mock_move("BRIDGE"))
    assert codenames_game.phase == TurnPhase.CLUE
    assert codenames_game.turns_used == 1
    assert codenames_game.revealed["BRIDGE"] is True
    assert not codenames_game.is_over()


def test_cooperative_win_condition_and_scores(codenames_game, mock_move):
    codenames_game.update_game(mock_move("ITEMS 3"))
    codenames_game.update_game(mock_move("APPLE"))
    codenames_game.update_game(mock_move("LEMON"))
    assert not codenames_game.is_over()
    codenames_game.update_game(mock_move("PEARL"))

    assert codenames_game.is_over()
    assert codenames_game.phase == TurnPhase.FINISHED
    assert codenames_game.get_scores() == {SPYMASTER_KEY: 1.0, GUESSER_KEY: 1.0}

    with pytest.raises(InvalidMoveError):
        codenames_game.update_game(mock_move("PASS"))


def test_assassin_hit_loses_immediately(codenames_game, mock_move):
    codenames_game.update_game(mock_move("FRUIT 2"))
    codenames_game.update_game(mock_move("APPLE"))
    assert codenames_game.get_scores()[SPYMASTER_KEY] > 0.0

    codenames_game.update_game(mock_move("VOLCANO"))
    assert codenames_game.is_over()
    assert codenames_game.assassin_hit is True
    assert codenames_game.get_scores() == {SPYMASTER_KEY: 0.0, GUESSER_KEY: 0.0}

    with pytest.raises(InvalidMoveError):
        codenames_game.update_game(mock_move("LEMON"))


def test_max_turns_ends_game_with_partial_score(codenames_players, fixed_roles, mock_move):
    game = CodenamesGame(
        players=codenames_players,
        roles=fixed_roles,
        max_turns=1,
        allow_bonus_guess=False,
    )
    game.update_game(mock_move("FRUIT 1"))
    game.update_game(mock_move("APPLE"))
    assert game.is_over()
    assert game.turns_used == 1
    assert game.get_scores() == {
        SPYMASTER_KEY: round(1 / 3, 4),
        GUESSER_KEY: round(1 / 3, 4),
    }


def test_display_and_export(codenames_game, mock_move):
    display_initial = codenames_game.display()
    assert "Phase: clue" in display_initial
    assert "Turns: 0/3" in display_initial
    assert "APPLE" in display_initial

    codenames_game.update_game(mock_move("FRUIT 2"))
    codenames_game.update_game(mock_move("APPLE"))

    display_mid = codenames_game.display()
    assert "Phase: guess" in display_mid
    assert "FRUIT 2" in display_mid
    assert "APPLE (target)" in display_mid

    exported = codenames_game.export()
    json.dumps(exported)
    assert exported["phase"] == "guess"
    assert exported["current_clue"] == ["FRUIT", 2]
    assert exported["revealed"]["APPLE"] is True
    assert exported["board"]["VOLCANO"] == "assassin"
    assert exported["turns_used"] == 0
    assert exported["max_turns"] == 3
    assert exported["assassin_hit"] is False
    assert exported["scores"] == {
        SPYMASTER_KEY: round(1 / 3, 4),
        GUESSER_KEY: round(1 / 3, 4),
    }
    assert exported["next_action"] == "MakeGuess"
    assert exported["player_key"] == GUESSER_KEY


def test_validation_metrics():
    clue_example = SimpleNamespace(
        remaining_targets=["APPLE", "LEMON"],
        remaining_neutrals=["BRIDGE"],
        assassin_word="VOLCANO",
    )
    assert codenames_clue_validation_metric(clue_example, SimpleNamespace(clue="FRUIT 2")) == 1
    assert codenames_clue_validation_metric(clue_example, SimpleNamespace(clue="FRUIT 3")) == 0
    assert codenames_clue_validation_metric(clue_example, SimpleNamespace(clue="APPLE 1")) == 0
    assert codenames_clue_validation_metric(clue_example, SimpleNamespace(clue="BAD CLUE 1")) == 0

    guess_example = SimpleNamespace(unrevealed_words=["APPLE", "LEMON", "BRIDGE"])
    assert codenames_guess_validation_metric(guess_example, SimpleNamespace(guess="APPLE")) == 1
    assert codenames_guess_validation_metric(guess_example, SimpleNamespace(guess="PASS")) == 1
    assert codenames_guess_validation_metric(guess_example, SimpleNamespace(guess="MISSING")) == 0
    assert codenames_guess_validation_metric(guess_example, SimpleNamespace(guess="")) == 0
