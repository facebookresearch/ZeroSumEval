# Copyright (c) Meta Platforms, Inc. and affiliates.

import pytest

from zero_sum_eval.core.game_state import InvalidMoveError
from zero_sum_eval.games.legal_argument.legal_argument_game import LegalArgumentGame
from zero_sum_eval.games.legal_argument.legal_argument_judge import _clamp_score
from zero_sum_eval.games.legal_argument.legal_argument_player import (
    DEFENSE_KEY,
    PROSECUTION_KEY,
)

ACTIONS = ["OpeningArgument", "Rebuttal", "ClosingArgument"]


class FakeEvaluation:
    def __init__(self, weighted_score):
        self.weighted_score = weighted_score

    def toDict(self):
        return {"weighted_score": self.weighted_score}


def make_players(base_player_config):
    players = {}
    for role in (PROSECUTION_KEY, DEFENSE_KEY):
        config = base_player_config(f"{role}_player", "legal_argument_player", ACTIONS)
        config["class"] = "legal_argument_player"
        players[role] = config
    return players


def make_game(base_player_config, **overrides):
    kwargs = {
        "players": make_players(base_player_config),
        "case": "The State v. Test: the defendant is charged with theft of a bicycle.",
        "rebuttal_rounds": 1,
        "judges": [{"name": "mock_judge", "model": "mock_model"}],
    }
    kwargs.update(overrides)
    return LegalArgumentGame(**kwargs)


def play_all(game, mock_move, moves):
    for index in range(moves):
        game.update_game(mock_move(f"argument {index}"))


@pytest.fixture
def legal_argument_game(base_player_config):
    game = make_game(base_player_config)

    def fake_judge(case, history, side):
        score = 9.0 if side == PROSECUTION_KEY else 6.0
        return FakeEvaluation(score)

    game.judge_module = fake_judge
    return game


def test_legal_argument_game_initialization(legal_argument_game):
    assert PROSECUTION_KEY in legal_argument_game.players
    assert DEFENSE_KEY in legal_argument_game.players
    assert legal_argument_game.case.startswith("The State v. Test")
    assert legal_argument_game.cases is None
    assert legal_argument_game.history == []
    assert legal_argument_game.rebuttal_rounds == 1
    assert legal_argument_game.get_scores() == {PROSECUTION_KEY: 0, DEFENSE_KEY: 0}
    assert not legal_argument_game.is_over()


def test_legal_argument_invalid_configuration(base_player_config):
    with pytest.raises(ValueError):
        make_game(base_player_config, rebuttal_rounds=-1)


def test_legal_argument_rebuttal_rounds_from_string(base_player_config, mock_move):
    game = make_game(base_player_config, rebuttal_rounds="1")
    game.judge_module = lambda case, history, side: FakeEvaluation(5.0)
    assert game.rebuttal_rounds == 1

    play_all(game, mock_move, 6)
    assert game.is_over()

    with pytest.raises(ValueError):
        make_game(base_player_config, rebuttal_rounds="not-a-number")


def test_legal_argument_action_progression(legal_argument_game, mock_move):
    action = legal_argument_game.get_next_action()
    assert action.name == "OpeningArgument"
    assert action.player_key == PROSECUTION_KEY

    legal_argument_game.update_game(mock_move("opening for the prosecution"))
    action = legal_argument_game.get_next_action()
    assert action.name == "OpeningArgument"
    assert action.player_key == DEFENSE_KEY

    legal_argument_game.update_game(mock_move("opening for the defense"))
    action = legal_argument_game.get_next_action()
    assert action.name == "Rebuttal"
    assert action.player_key == PROSECUTION_KEY
    assert "opening for the defense" in action.inputs["history"]


def test_legal_argument_rejects_empty_moves(legal_argument_game, mock_move):
    with pytest.raises(InvalidMoveError):
        legal_argument_game.update_game(mock_move("   "))
    assert legal_argument_game.history == []


def test_legal_argument_prosecution_win(legal_argument_game, mock_move):
    # 2 openings + 2 rebuttals (1 round) + 2 closings
    for index in range(6):
        legal_argument_game.update_game(mock_move(f"argument {index}"))
        if index < 5:
            assert not legal_argument_game.is_over()

    assert legal_argument_game.is_over()
    assert legal_argument_game.verdict == "ProsecutionWin"
    assert legal_argument_game.get_scores() == {PROSECUTION_KEY: 1, DEFENSE_KEY: 0}
    assert legal_argument_game.weighted_scores[PROSECUTION_KEY] == 9.0
    assert legal_argument_game.weighted_scores[DEFENSE_KEY] == 6.0

    with pytest.raises(InvalidMoveError):
        legal_argument_game.update_game(mock_move("late argument"))


def test_legal_argument_defense_win(base_player_config, mock_move):
    game = make_game(base_player_config)

    def fake_judge(case, history, side):
        score = 4.0 if side == PROSECUTION_KEY else 11.0
        return FakeEvaluation(score)

    game.judge_module = fake_judge
    play_all(game, mock_move, 6)

    assert game.verdict == "DefenseWin"
    assert game.get_scores() == {PROSECUTION_KEY: 0, DEFENSE_KEY: 1}


def test_legal_argument_multiple_judges_aggregate(base_player_config, mock_move):
    game = make_game(base_player_config, judges=[
        {"name": "judge_a", "model": "model_a"},
        {"name": "judge_b", "model": "model_b"},
    ])
    game.judge_module = lambda case, history, side: FakeEvaluation(
        9.0 if side == PROSECUTION_KEY else 6.0
    )
    play_all(game, mock_move, 6)

    assert game.verdict == "ProsecutionWin"
    assert game.weighted_scores == {PROSECUTION_KEY: 18.0, DEFENSE_KEY: 12.0}
    assert set(game.evaluations) == {"judge_a", "judge_b"}


def test_legal_argument_duplicate_judge_names(base_player_config, mock_move):
    game = make_game(base_player_config, judges=[
        {"name": "same", "model": "model_a"},
        {"name": "same", "model": "model_b"},
    ])
    game.judge_module = lambda case, history, side: FakeEvaluation(5.0)
    play_all(game, mock_move, 6)

    assert set(game.evaluations) == {"same", "same-1"}


def test_legal_argument_tie(legal_argument_game, mock_move):
    def tied_judge(case, history, side):
        return FakeEvaluation(5.0)

    legal_argument_game.judge_module = tied_judge
    play_all(legal_argument_game, mock_move, 6)

    assert legal_argument_game.verdict == "Tie"
    assert legal_argument_game.get_scores() == {PROSECUTION_KEY: 0.5, DEFENSE_KEY: 0.5}


def test_legal_argument_without_rebuttals(base_player_config, mock_move):
    game = make_game(base_player_config, rebuttal_rounds=0)
    game.judge_module = lambda case, history, side: FakeEvaluation(1.0)

    names = []
    for _ in range(4):
        names.append(game.get_next_action().name)
        game.update_game(mock_move("argument"))

    assert names == ["OpeningArgument", "OpeningArgument", "ClosingArgument", "ClosingArgument"]
    assert game.is_over()


def test_legal_argument_clamps_rubric_scores():
    assert _clamp_score(0) == 1
    assert _clamp_score(1) == 1
    assert _clamp_score(3) == 3
    assert _clamp_score(5) == 5
    assert _clamp_score(7) == 5
    assert _clamp_score("4") == 4
    assert _clamp_score(4.6) == 5
    with pytest.raises(ValueError):
        _clamp_score("not-a-number")


def test_legal_argument_player_definitions():
    definitions = LegalArgumentGame.player_definitions()
    keys = {definition.player_key for definition in definitions}
    assert keys == {PROSECUTION_KEY, DEFENSE_KEY}
    for definition in definitions:
        assert definition.actions == ACTIONS


def test_legal_argument_display(legal_argument_game):
    display_str = legal_argument_game.display()
    assert "OpeningArgument" in display_str
    assert "The State v. Test" in display_str
    assert "Final Verdict" not in display_str


def test_legal_argument_export(legal_argument_game):
    export_dict = legal_argument_game.export()
    assert export_dict["case"].startswith("The State v. Test")
    assert export_dict["history"] == []
    assert export_dict["verdict"] is None
    assert "next_action" in export_dict
