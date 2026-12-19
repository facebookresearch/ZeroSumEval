# Copyright (c) Meta Platforms, Inc. and affiliates.

import pytest

from zero_sum_eval.core.game_state import InvalidMoveError
from zero_sum_eval.games.werewolf.werewolf_game import (
    DOCTOR_ROLE,
    SEER_ROLE,
    VILLAGER_ROLE,
    WEREWOLF_ROLE,
    WerewolfGame,
)
from zero_sum_eval.games.werewolf.werewolf_player import PLAYER_KEYS, WerewolfPlayer

ACTIONS = ["Discuss", "Vote", "NightKill", "Investigate", "Protect"]

ROLES_6 = {
    "player_1": WEREWOLF_ROLE,
    "player_2": WEREWOLF_ROLE,
    "player_3": SEER_ROLE,
    "player_4": DOCTOR_ROLE,
    "player_5": VILLAGER_ROLE,
    "player_6": VILLAGER_ROLE,
}

ROLES_4 = {
    "player_1": WEREWOLF_ROLE,
    "player_2": SEER_ROLE,
    "player_3": DOCTOR_ROLE,
    "player_4": VILLAGER_ROLE,
}


def make_players(base_player_config, count=6):
    players = {}
    for key in PLAYER_KEYS[:count]:
        config = base_player_config(f"mock_{key}", "werewolf_player", ACTIONS)
        config["class"] = "werewolf_player"
        players[key] = config
    return players


def make_game(base_player_config, **overrides):
    kwargs = {
        "players": make_players(base_player_config),
        "roles": dict(ROLES_6),
    }
    kwargs.update(overrides)
    return WerewolfGame(**kwargs)


def finish_discussion(game, mock_move):
    count = 0
    while not game.is_over() and game.get_next_action().name == "Discuss":
        game.update_game(mock_move(f"discussion statement {count}"))
        count += 1
    return count


def cast_votes(game, mock_move, votes_by_actor):
    count = 0
    while not game.is_over() and game.get_next_action().name == "Vote":
        action = game.get_next_action()
        game.update_game(mock_move(votes_by_actor[action.player_key]))
        count += 1
    return count


def play_protected_night(game, mock_move):
    assert game.get_next_action().name == "NightKill"
    game.update_game(mock_move("player_5"))
    assert game.get_next_action().name == "Investigate"
    game.update_game(mock_move("player_1"))
    assert game.get_next_action().name == "Protect"
    game.update_game(mock_move("player_5"))


@pytest.fixture
def werewolf_game(base_player_config):
    return make_game(base_player_config)


def test_werewolf_game_initialization(werewolf_game):
    assert set(werewolf_game.players) == set(PLAYER_KEYS[:6])
    assert werewolf_game.num_players == 6
    assert werewolf_game.roles == ROLES_6
    assert werewolf_game.alive == PLAYER_KEYS[:6]
    assert werewolf_game.day == 1
    assert werewolf_game.phase == "night"
    assert not werewolf_game.is_over()
    assert werewolf_game.get_scores() == {seat: 0 for seat in PLAYER_KEYS[:6]}
    assert set(werewolf_game.players["player_1"].action_fn_dict) == set(ACTIONS)

    action = werewolf_game.get_next_action()
    assert action.name == "NightKill"
    assert action.player_key == "player_1"
    assert action.inputs["role"] == WEREWOLF_ROLE
    assert action.inputs["teammates"] == "player_2"
    assert "player_2" not in action.inputs["alive_players"]
    assert "player_5" in action.inputs["alive_players"]


def test_werewolf_random_role_assignment(base_player_config):
    game = make_game(base_player_config, roles=None)
    roles = list(game.roles.values())
    assert roles.count(WEREWOLF_ROLE) == 2
    assert roles.count(SEER_ROLE) == 1
    assert roles.count(DOCTOR_ROLE) == 1
    assert roles.count(VILLAGER_ROLE) == 2


def test_werewolf_four_players_uses_optional_seats(base_player_config):
    game = make_game(
        base_player_config,
        players=make_players(base_player_config, count=4),
        roles=dict(ROLES_4),
    )
    assert game.num_players == 4
    assert game.seats == PLAYER_KEYS[:4]
    assert game.get_next_action().player_key == "player_1"


def test_werewolf_invalid_configuration(base_player_config):
    with pytest.raises(ValueError):
        make_game(
            base_player_config,
            players=make_players(base_player_config, count=3),
            roles={key: ROLES_4[key] for key in PLAYER_KEYS[:3]},
        )

    gap_players = make_players(base_player_config, count=5)
    gap_players["player_7"] = gap_players.pop("player_5")
    with pytest.raises(ValueError):
        make_game(base_player_config, players=gap_players)

    with pytest.raises(ValueError):
        make_game(base_player_config, roles={key: ROLES_6[key] for key in PLAYER_KEYS[:5]})

    with pytest.raises(ValueError):
        make_game(base_player_config, roles={**ROLES_6, "player_1": "wizard"})

    no_wolves = dict(ROLES_6)
    no_wolves["player_1"] = VILLAGER_ROLE
    no_wolves["player_2"] = VILLAGER_ROLE
    with pytest.raises(ValueError):
        make_game(base_player_config, roles=no_wolves)

    too_many_wolves = dict(ROLES_6)
    too_many_wolves["player_3"] = WEREWOLF_ROLE
    with pytest.raises(ValueError):
        make_game(base_player_config, roles=too_many_wolves)

    with pytest.raises(ValueError):
        make_game(base_player_config, roles=None, num_wolves="many")

    with pytest.raises(ValueError):
        make_game(base_player_config, roles=None, num_wolves=0)

    with pytest.raises(ValueError):
        make_game(base_player_config, roles=None, num_wolves=3)


def test_werewolf_night_phase_and_protection(werewolf_game, mock_move):
    play_protected_night(werewolf_game, mock_move)

    assert werewolf_game.alive == PLAYER_KEYS[:6]
    assert werewolf_game.phase == "day"
    assert werewolf_game.day == 1
    assert werewolf_game.history[-1] == {
        "day": 1,
        "phase": "night",
        "action": "Protected",
        "player": "player_5",
    }
    assert werewolf_game.investigations["player_3"] == [
        {
            "day": 1,
            "target": "player_1",
            "alignment": WEREWOLF_ROLE,
            "move": "player_1",
        }
    ]

    action = werewolf_game.get_next_action()
    assert action.name == "Discuss"
    assert action.player_key == "player_1"
    assert action.inputs["teammates"] == "player_2"


def test_werewolf_seer_private_info_when_discussing(werewolf_game, mock_move):
    play_protected_night(werewolf_game, mock_move)

    assert werewolf_game.get_next_action().player_key == "player_1"
    werewolf_game.update_game(mock_move("I am a villager."))
    werewolf_game.update_game(mock_move("Nothing to see here."))

    action = werewolf_game.get_next_action()
    assert action.player_key == "player_3"
    assert action.inputs["role"] == SEER_ROLE
    assert "player_1 is werewolf" in action.inputs["private_info"]


def test_werewolf_night_kill_without_protection(werewolf_game, mock_move):
    werewolf_game.update_game(mock_move("player_5"))
    werewolf_game.update_game(mock_move("player_6"))
    werewolf_game.update_game(mock_move("player_4"))

    assert "player_5" not in werewolf_game.alive
    assert werewolf_game.phase == "day"
    assert werewolf_game.history[-1] == {
        "day": 1,
        "phase": "night",
        "action": "Killed",
        "player": "player_5",
    }
    assert werewolf_game.investigations["player_3"][0]["alignment"] == "not werewolf"
    assert werewolf_game.get_next_action().player_key == "player_1"


def test_werewolf_night_skips_missing_special_roles(base_player_config, mock_move):
    roles = {
        "player_1": WEREWOLF_ROLE,
        "player_2": VILLAGER_ROLE,
        "player_3": VILLAGER_ROLE,
        "player_4": VILLAGER_ROLE,
    }
    game = make_game(
        base_player_config,
        players=make_players(base_player_config, count=4),
        roles=roles,
    )

    assert game.get_next_action().name == "NightKill"
    game.update_game(mock_move("player_2"))

    assert game.phase == "day"
    assert game.alive == ["player_1", "player_3", "player_4"]
    assert game.history[-1]["action"] == "Killed"
    assert game.get_next_action().name == "Discuss"


def test_werewolf_rejects_invalid_moves(werewolf_game, mock_move):
    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move("   "))
    assert werewolf_game.alive == PLAYER_KEYS[:6]
    assert werewolf_game.day == 1

    # Werewolves cannot target other werewolves.
    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move("player_2"))

    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move("player_9"))

    werewolf_game.update_game(mock_move("player_5"))

    # The seer cannot investigate themselves and cannot target two players at once.
    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move("player_3"))
    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move("player_1 and player_2"))

    werewolf_game.update_game(mock_move("player_1"))
    werewolf_game.update_game(mock_move("player_5"))

    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move(""))

    werewolf_game.update_game(mock_move("player_1 speaks"))
    werewolf_game.update_game(mock_move("player_2 speaks"))
    werewolf_game.update_game(mock_move("player_3 speaks"))
    werewolf_game.update_game(mock_move("player_4 speaks"))
    werewolf_game.update_game(mock_move("player_5 speaks"))
    werewolf_game.update_game(mock_move("player_6 speaks"))

    action = werewolf_game.get_next_action()
    assert action.name == "Vote"
    assert action.player_key == "player_1"
    assert "player_1" not in action.inputs["alive_players"]

    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move("player_1"))


def test_werewolf_vote_tie_eliminates_no_one(werewolf_game, mock_move):
    play_protected_night(werewolf_game, mock_move)
    assert finish_discussion(werewolf_game, mock_move) == 6

    cast_votes(
        werewolf_game,
        mock_move,
        {
            "player_1": "player_2",
            "player_2": "player_1",
            "player_3": "player_4",
            "player_4": "player_3",
            "player_5": "player_6",
            "player_6": "player_5",
        },
    )

    assert werewolf_game.alive == PLAYER_KEYS[:6]
    assert werewolf_game.history[-1]["action"] == "NoElimination"
    assert werewolf_game.history[-1]["players"] == PLAYER_KEYS[:6]
    assert werewolf_game.day == 2
    assert werewolf_game.phase == "night"
    assert werewolf_game.get_next_action().name == "NightKill"


def test_werewolf_werewolves_win(werewolf_game, mock_move):
    werewolf_game.update_game(mock_move("player_5"))
    werewolf_game.update_game(mock_move("player_6"))
    werewolf_game.update_game(mock_move("player_4"))
    finish_discussion(werewolf_game, mock_move)

    cast_votes(
        werewolf_game,
        mock_move,
        {
            "player_1": "player_3",
            "player_2": "player_3",
            "player_3": "player_1",
            "player_4": "player_3",
            "player_6": "player_1",
        },
    )

    assert werewolf_game.is_over()
    assert werewolf_game.winner == "werewolves"
    assert "player_3" not in werewolf_game.alive
    assert werewolf_game.get_scores() == {
        "player_1": 1,
        "player_2": 1,
        "player_3": 0,
        "player_4": 0,
        "player_5": 0,
        "player_6": 0,
    }

    with pytest.raises(InvalidMoveError):
        werewolf_game.update_game(mock_move("player_4"))


def test_werewolf_villagers_win(werewolf_game, mock_move):
    play_protected_night(werewolf_game, mock_move)
    finish_discussion(werewolf_game, mock_move)

    cast_votes(
        werewolf_game,
        mock_move,
        {
            "player_1": "player_3",
            "player_2": "player_1",
            "player_3": "player_1",
            "player_4": "player_1",
            "player_5": "player_1",
            "player_6": "player_1",
        },
    )
    assert not werewolf_game.is_over()
    assert werewolf_game.alive == ["player_2", "player_3", "player_4", "player_5", "player_6"]
    assert werewolf_game.phase == "night"
    assert werewolf_game.day == 2

    # The remaining werewolf attacks the seer, but the doctor protects them.
    assert werewolf_game.get_next_action().player_key == "player_2"
    werewolf_game.update_game(mock_move("player_3"))
    assert werewolf_game.get_next_action().name == "Investigate"
    werewolf_game.update_game(mock_move("player_2"))
    assert werewolf_game.get_next_action().name == "Protect"
    werewolf_game.update_game(mock_move("player_3"))

    assert werewolf_game.phase == "day"
    assert werewolf_game.history[-1]["action"] == "Protected"
    finish_discussion(werewolf_game, mock_move)

    cast_votes(
        werewolf_game,
        mock_move,
        {
            "player_2": "player_3",
            "player_3": "player_2",
            "player_4": "player_2",
            "player_5": "player_2",
            "player_6": "player_2",
        },
    )

    assert werewolf_game.is_over()
    assert werewolf_game.winner == "villagers"
    assert werewolf_game.get_scores() == {
        "player_1": 0,
        "player_2": 0,
        "player_3": 1,
        "player_4": 1,
        "player_5": 1,
        "player_6": 1,
    }


def test_werewolf_player_definitions():
    definitions = WerewolfGame.player_definitions()
    assert [definition.player_key for definition in definitions] == PLAYER_KEYS
    for index, definition in enumerate(definitions):
        assert definition.actions == ACTIONS
        assert definition.default_player_class is WerewolfPlayer
        assert definition.optional == (index >= 4)


def test_werewolf_display_and_export(werewolf_game, base_player_config, mock_move):
    display_str = werewolf_game.display()
    assert "Day 1" in display_str
    assert "Next action: NightKill by player_1" in display_str
    assert "Winner" not in display_str

    export = werewolf_game.export()
    assert export["day"] == 1
    assert export["phase"] == "night"
    assert export["roles"] == ROLES_6
    assert export["alive"] == PLAYER_KEYS[:6]
    assert export["dead"] == []
    assert export["history"] == []
    assert export["winner"] is None
    assert export["next_action"] == "NightKill"
    assert export["player_key"] == "player_1"
    assert "zseval_version" in export

    play_protected_night(werewolf_game, mock_move)
    export = werewolf_game.export()
    assert export["phase"] == "day"
    assert set(export["night_actions"]) == {"werewolf", "seer", "doctor"}
    assert export["investigations"]["player_3"][0]["target"] == "player_1"
    assert export["next_action"] == "Discuss"

    # Start a fresh game with a night kill so the next vote can end the game.
    werewolf_game = make_game(base_player_config)
    werewolf_game.update_game(mock_move("player_5"))
    werewolf_game.update_game(mock_move("player_1"))
    werewolf_game.update_game(mock_move("player_4"))
    finish_discussion(werewolf_game, mock_move)
    cast_votes(
        werewolf_game,
        mock_move,
        {
            "player_1": "player_3",
            "player_2": "player_3",
            "player_3": "player_1",
            "player_4": "player_3",
            "player_6": "player_1",
        },
    )

    assert werewolf_game.is_over()
    export = werewolf_game.export()
    assert export["winner"] == "werewolves"
    assert export["next_action"] == "GameOver"
    assert "Winner: werewolves" in werewolf_game.display()
