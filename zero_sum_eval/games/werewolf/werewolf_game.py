# Copyright (c) Meta Platforms, Inc. and affiliates.

import random
import re
from collections import Counter
from typing import Dict, List, Optional

from zero_sum_eval.core.game_state import Action, GameState, PlayerDefinition
from zero_sum_eval.core.registry import GAME_REGISTRY
from zero_sum_eval.games.werewolf.werewolf_player import PLAYER_KEYS, WerewolfPlayer
from zero_sum_eval.utils.types import InvalidMoveError, Move

WEREWOLF_ROLE = "werewolf"
SEER_ROLE = "seer"
DOCTOR_ROLE = "doctor"
VILLAGER_ROLE = "villager"
ROLES = (WEREWOLF_ROLE, SEER_ROLE, DOCTOR_ROLE, VILLAGER_ROLE)

NIGHT_STEPS = ("werewolf", "seer", "doctor")
MIN_PLAYERS = 4
MAX_PLAYERS = 8


@GAME_REGISTRY.register("werewolf")
class WerewolfGame(GameState):
    """
    A simplified multi-player game of Werewolf/Mafia.

    Roles are assigned to seat-based player keys (for example ``player_1``), so
    configs and public history never reveal who holds which role. Each day has a
    discussion phase followed by a vote. Each night the living werewolves kill one
    non-werewolf, the seer investigates one player, and the doctor protects one
    player. The werewolves win when they are at least as numerous as the other
    living players; the villagers win when all werewolves are dead.

    The actions for this game are:
        Discuss
        Vote
        NightKill
        Investigate
        Protect
    """

    def __init__(
        self,
        num_wolves: Optional[int] = None,
        roles: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> None:
        """Create a game from a player config, with optional fixed role assignment."""
        super().__init__(**kwargs)

        self.seats = sorted(self.players.keys(), key=self._seat_number)
        self.num_players = len(self.seats)
        if not (MIN_PLAYERS <= self.num_players <= MAX_PLAYERS):
            raise ValueError(
                f"Werewolf requires between {MIN_PLAYERS} and {MAX_PLAYERS} players, got {self.num_players}"
            )

        expected_seats = [f"player_{index}" for index in range(1, self.num_players + 1)]
        if self.seats != expected_seats:
            raise ValueError(
                f"Werewolf player keys must be contiguous seats {', '.join(expected_seats)}"
            )

        if roles is not None:
            self.roles = self._validate_roles(roles)
        else:
            self.roles = self._random_roles(num_wolves)

        self.investigations = {
            seat: [] for seat in self.seats if self.roles[seat] == SEER_ROLE
        }
        self.alive = list(self.seats)
        self.day = 1
        self.phase = "night"
        self.history: List[Dict] = []
        self.night_step = "werewolf"
        self.night_kill = None
        self.night_protected = None
        self.night_actions: Dict[str, Dict] = {}
        self.votes: Dict[str, str] = {}
        self.discussion_index = 0
        self.vote_index = 0
        self.winner: Optional[str] = None

    @staticmethod
    def _seat_number(seat: str) -> int:
        if not seat.startswith("player_"):
            raise ValueError(f"Invalid werewolf player key: {seat}")
        try:
            return int(seat.split("_", 1)[1])
        except ValueError as e:
            raise ValueError(f"Invalid werewolf player key: {seat}") from e

    def _validate_roles(self, roles: Dict[str, str]) -> Dict[str, str]:
        if set(roles.keys()) != set(self.seats):
            raise ValueError(
                f"Role assignment must cover exactly these players: {', '.join(self.seats)}"
            )
        for seat, role in roles.items():
            if role not in ROLES:
                raise ValueError(
                    f"Invalid role for {seat}: {role}. Choose from: {', '.join(ROLES)}"
                )

        wolves = [seat for seat in self.seats if roles[seat] == WEREWOLF_ROLE]
        if not wolves:
            raise ValueError("At least one werewolf is required")
        if len(wolves) >= self.num_players - len(wolves):
            raise ValueError("Werewolves must be fewer than the other players at the start")
        return {seat: roles[seat] for seat in self.seats}

    def _random_roles(self, num_wolves: Optional[int]) -> Dict[str, str]:
        if num_wolves is None:
            num_wolves = max(1, self.num_players // 3)
        try:
            num_wolves = int(num_wolves)
        except (TypeError, ValueError) as e:
            raise ValueError("num_wolves must be an integer") from e

        if num_wolves < 1:
            raise ValueError("num_wolves must be at least 1")
        if num_wolves >= self.num_players - num_wolves:
            raise ValueError("Werewolves must be fewer than the other players at the start")
        if num_wolves + 2 > self.num_players:
            raise ValueError("Not enough players to assign the seer and doctor")

        role_list = [WEREWOLF_ROLE] * num_wolves + [SEER_ROLE, DOCTOR_ROLE]
        role_list += [VILLAGER_ROLE] * (self.num_players - len(role_list))
        random.shuffle(role_list)
        return {seat: role for seat, role in zip(self.seats, role_list)}

    def _alive_with_role(self, role: str) -> List[str]:
        return [seat for seat in self.alive if self.roles[seat] == role]

    def _teammates(self, seat: str) -> str:
        if self.roles[seat] != WEREWOLF_ROLE:
            return "none"
        teammates = [
            other
            for other in self.seats
            if other != seat and self.roles[other] == WEREWOLF_ROLE
        ]
        return self._format_players(teammates)

    @staticmethod
    def _format_players(players: List[str]) -> str:
        return ", ".join(players) if players else "none"

    def _private_info(self, seat: str) -> str:
        role = self.roles[seat]
        if role == WEREWOLF_ROLE:
            return "You are a werewolf. Work with your fellow werewolves to eliminate the others."
        if role == SEER_ROLE:
            results = self.investigations.get(seat, [])
            if not results:
                return "You are the seer. You have not investigated anyone yet."
            lines = ["You are the seer. Your investigations so far:"]
            for result in results:
                lines.append(
                    f"- Day {result['day']}: {result['target']} is {result['alignment']}."
                )
            return "\n".join(lines)
        if role == DOCTOR_ROLE:
            return "You are the doctor. Each night you may protect one living player from the werewolves."
        return "You are a villager. Work with the other villagers to find and eliminate the werewolves."

    def _next_night_step(self) -> Optional[str]:
        if self.night_step in NIGHT_STEPS:
            start = NIGHT_STEPS.index(self.night_step)
        else:
            start = len(NIGHT_STEPS)

        for step in NIGHT_STEPS[start:]:
            if step == "werewolf" and self._alive_with_role(WEREWOLF_ROLE):
                return step
            if step == "seer" and self._alive_with_role(SEER_ROLE):
                return step
            if step == "doctor" and self._alive_with_role(DOCTOR_ROLE):
                return step
        return None

    def _action_inputs(self, actor: str, candidates: List[str]) -> Dict[str, str]:
        return {
            "role": self.roles[actor],
            "teammates": self._teammates(actor),
            "private_info": self._private_info(actor),
            "alive_players": self._format_players(candidates),
            "history": self.formatted_move_history(),
        }

    def _start_night(self) -> None:
        self.phase = "night"
        self.night_step = "werewolf"
        self.night_kill = None
        self.night_protected = None
        self.night_actions = {}

    def _start_day(self) -> None:
        self.phase = "day"
        self.discussion_index = 0
        self.votes = {}
        self.vote_index = 0

    def get_next_action(self) -> Action:
        """Return the next night or day action, or a terminal GameOver action."""
        if self.is_over():
            return Action(name="GameOver", player_key=self.seats[0], inputs={})

        if self.phase == "night":
            step = self._next_night_step()
            if step is None:
                return Action(name="GameOver", player_key=self.seats[0], inputs={})

            if step == "werewolf":
                actor = self._alive_with_role(WEREWOLF_ROLE)[0]
                candidates = [
                    seat for seat in self.alive if self.roles[seat] != WEREWOLF_ROLE
                ]
                return Action(
                    name="NightKill",
                    player_key=actor,
                    inputs=self._action_inputs(actor, candidates),
                )

            if step == "seer":
                actor = self._alive_with_role(SEER_ROLE)[0]
                candidates = [seat for seat in self.alive if seat != actor]
                return Action(
                    name="Investigate",
                    player_key=actor,
                    inputs=self._action_inputs(actor, candidates),
                )

            actor = self._alive_with_role(DOCTOR_ROLE)[0]
            return Action(
                name="Protect",
                player_key=actor,
                inputs=self._action_inputs(actor, list(self.alive)),
            )

        if self.discussion_index < len(self.alive):
            actor = self.alive[self.discussion_index]
            return Action(
                name="Discuss",
                player_key=actor,
                inputs=self._action_inputs(actor, list(self.alive)),
            )

        actor = self.alive[self.vote_index]
        candidates = [seat for seat in self.alive if seat != actor]
        return Action(
            name="Vote",
            player_key=actor,
            inputs=self._action_inputs(actor, candidates),
        )

    def _candidates_for(self, action: Action) -> List[str]:
        if action.name == "NightKill":
            return [seat for seat in self.alive if self.roles[seat] != WEREWOLF_ROLE]
        if action.name == "Investigate":
            return [seat for seat in self.alive if seat != action.player_key]
        if action.name == "Protect":
            return list(self.alive)
        if action.name == "Vote":
            return [seat for seat in self.alive if seat != action.player_key]
        raise InvalidMoveError(f"Unsupported action: {action.name}")

    @staticmethod
    def _parse_target(value: str, candidates: List[str]) -> str:
        if not isinstance(value, str) or not value.strip():
            raise InvalidMoveError("A target player key is required")

        lowered = value.lower()
        mentioned = {
            f"player_{number}" for number in re.findall(r"player[_ ]?(\d+)", lowered)
        }
        matches = [candidate for candidate in candidates if candidate in mentioned]

        if not matches:
            matches = [
                candidate
                for candidate in candidates
                if re.search(
                    rf"(?<![a-z0-9_]){re.escape(candidate.lower())}(?![0-9])",
                    lowered,
                )
            ]

        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise InvalidMoveError(
                f"Move targets multiple players: {', '.join(matches)}"
            )
        raise InvalidMoveError(
            f"Target must be one of the eligible players: {', '.join(candidates)}"
        )

    def update_game(self, move: Move):
        """Apply a move to the current phase and advance the game state."""
        if self.is_over():
            raise InvalidMoveError("The game is already over")

        action = self.get_next_action()

        if action.name == "Discuss":
            if not isinstance(move.value, str) or not move.value.strip():
                raise InvalidMoveError("A discussion statement cannot be empty")
            self.history.append(
                {
                    "day": self.day,
                    "phase": "day",
                    "action": "Discuss",
                    "player": action.player_key,
                    "move": move.value,
                }
            )
            self.discussion_index += 1
            return

        target = self._parse_target(move.value, self._candidates_for(action))

        if action.name == "NightKill":
            self.night_kill = target
            self.night_actions["werewolf"] = {
                "actor": action.player_key,
                "target": target,
                "move": move.value,
            }
            self.night_step = "seer"
            self._advance_night()
        elif action.name == "Investigate":
            alignment = (
                WEREWOLF_ROLE
                if self.roles[target] == WEREWOLF_ROLE
                else "not werewolf"
            )
            self.investigations.setdefault(action.player_key, []).append(
                {
                    "day": self.day,
                    "target": target,
                    "alignment": alignment,
                    "move": move.value,
                }
            )
            self.night_actions["seer"] = {
                "actor": action.player_key,
                "target": target,
                "move": move.value,
            }
            self.night_step = "doctor"
            self._advance_night()
        elif action.name == "Protect":
            self.night_protected = target
            self.night_actions["doctor"] = {
                "actor": action.player_key,
                "target": target,
                "move": move.value,
            }
            self.night_step = "done"
            self._advance_night()
        elif action.name == "Vote":
            self.votes[action.player_key] = target
            self.history.append(
                {
                    "day": self.day,
                    "phase": "day",
                    "action": "Vote",
                    "player": action.player_key,
                    "target": target,
                }
            )
            self.vote_index += 1
            if self.vote_index >= len(self.alive):
                self._resolve_vote()
        else:
            raise InvalidMoveError(f"Unsupported action: {action.name}")

    def _advance_night(self) -> None:
        if self._next_night_step() is None:
            self._resolve_night()

    def _resolve_night(self) -> None:
        victim = self.night_kill
        protected = self.night_protected

        if victim is not None:
            if victim == protected:
                self.history.append(
                    {
                        "day": self.day,
                        "phase": "night",
                        "action": "Protected",
                        "player": victim,
                    }
                )
            else:
                if victim in self.alive:
                    self.alive.remove(victim)
                self.history.append(
                    {
                        "day": self.day,
                        "phase": "night",
                        "action": "Killed",
                        "player": victim,
                    }
                )

        self._check_winner()
        if self.winner is None:
            self._start_day()

    def _resolve_vote(self) -> None:
        counts = Counter(self.votes.values())
        if counts:
            highest = max(counts.values())
            leaders = sorted(
                (seat for seat, count in counts.items() if count == highest),
                key=self._seat_number,
            )
            if len(leaders) == 1:
                eliminated = leaders[0]
                if eliminated in self.alive:
                    self.alive.remove(eliminated)
                self.history.append(
                    {
                        "day": self.day,
                        "phase": "day",
                        "action": "Eliminated",
                        "player": eliminated,
                        "tally": dict(counts),
                    }
                )
            else:
                self.history.append(
                    {
                        "day": self.day,
                        "phase": "day",
                        "action": "NoElimination",
                        "players": leaders,
                        "tally": dict(counts),
                    }
                )

        self.votes = {}
        self.vote_index = 0
        self._check_winner()
        if self.winner is None:
            self.day += 1
            self._start_night()

    def _check_winner(self) -> None:
        wolves = self._alive_with_role(WEREWOLF_ROLE)
        others = [seat for seat in self.alive if self.roles[seat] != WEREWOLF_ROLE]

        if not wolves:
            self.winner = "villagers"
        elif len(wolves) >= len(others):
            self.winner = "werewolves"

    def is_over(self) -> bool:
        """Return True once a winner has been decided."""
        return self.winner is not None

    def get_scores(self) -> Dict[str, float]:
        """Return 1 for players on the winning team and 0 otherwise."""
        if self.winner is None:
            return {seat: 0 for seat in self.seats}
        if self.winner == "werewolves":
            return {
                seat: 1 if self.roles[seat] == WEREWOLF_ROLE else 0
                for seat in self.seats
            }
        return {
            seat: 0 if self.roles[seat] == WEREWOLF_ROLE else 1
            for seat in self.seats
        }

    def formatted_move_history(self) -> str:
        """Format the public history for use in player prompts."""
        entries = []
        for entry in self.history:
            day = entry["day"]
            action = entry["action"]
            if action == "Discuss":
                entries.append(
                    f"==== Day {day} | Discuss | {entry['player']} ====\n{entry['move']}"
                )
            elif action == "Vote":
                entries.append(
                    f"==== Day {day} | Vote | {entry['player']} -> {entry['target']} ===="
                )
            elif action == "Killed":
                entries.append(
                    f"==== Day {day} | Night | {entry['player']} was killed ===="
                )
            elif action == "Protected":
                entries.append(
                    f"==== Day {day} | Night | {entry['player']} was attacked but protected ===="
                )
            elif action == "Eliminated":
                entries.append(
                    f"==== Day {day} | Vote | {entry['player']} was eliminated ===="
                )
            elif action == "NoElimination":
                entries.append(
                    f"==== Day {day} | Vote | No one was eliminated (tie) ===="
                )
        return "\n\n".join(entries)

    @classmethod
    def player_definitions(cls) -> List[PlayerDefinition]:
        """Define up to eight seat-based players; seats after the minimum are optional."""
        actions = ["Discuss", "Vote", "NightKill", "Investigate", "Protect"]
        return [
            PlayerDefinition(
                player_key=player_key,
                actions=list(actions),
                default_player_class=WerewolfPlayer,
                optional=index > MIN_PLAYERS,
            )
            for index, player_key in enumerate(PLAYER_KEYS, start=1)
        ]

    def display(self) -> str:
        """Return a human-readable snapshot of the game for logging."""
        lines = [f"Day {self.day} | Phase: {self.phase}"]
        if not self.is_over():
            next_action = self.get_next_action()
            lines.append(f"Next action: {next_action.name} by {next_action.player_key}")
        lines.append(
            "Roles: " + ", ".join(f"{seat}={self.roles[seat]}" for seat in self.seats)
        )
        lines.append("Alive: " + self._format_players(self.alive))
        dead = [seat for seat in self.seats if seat not in self.alive]
        lines.append("Dead: " + self._format_players(dead))
        history_text = self.formatted_move_history()
        if history_text:
            lines.append("History:\n" + history_text)
        if self.is_over():
            lines.append(f"Winner: {self.winner}")
        return "\n".join(lines)

    def export(self):
        """Export the game state, including hidden roles and private night actions."""
        return {
            "day": self.day,
            "phase": self.phase,
            "roles": dict(self.roles),
            "alive": list(self.alive),
            "dead": [seat for seat in self.seats if seat not in self.alive],
            "history": list(self.history),
            "night_actions": dict(self.night_actions),
            "investigations": {
                seat: list(entries) for seat, entries in self.investigations.items()
            },
            "winner": self.winner,
            "scores": self.get_scores(),
        }
