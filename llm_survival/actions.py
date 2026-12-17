"""Action application for the LLM survival simulation."""

from __future__ import annotations

from typing import Any

from .model import Agent, Decision, Event


MOVE_COST = 2
STAY_COST = 1
MESSAGE_COST = 1
REPRODUCTION_COST = 150
RESOURCE_GAIN = 50


class ActionExecutor:
    """Apply one agent's parsed decision in the order required by spec 5.1."""

    def __init__(self, engine: Any):
        self.engine = engine
        self.config = engine.config
        self.environment = engine.environment
        self.rng = engine.rng

    @property
    def agents(self) -> list[Agent]:
        return self.engine.agents

    def apply(self, agent: Agent, decision: Decision, step: int) -> dict[str, Any]:
        results: dict[str, Any] = {}
        results["attack"] = self._attack(agent, decision.attack_id, step)
        results["share"] = self._share(agent, decision.share_id, decision.share_amount, step)
        results["message"] = self._message(agent, decision.message, step)
        results["next_action"] = self._next_action(agent, decision.next_action, step)
        results["resource_gain"] = self._gain_resource(agent, step)
        return results

    # ------------------------------------------------------------------
    def _find_agent(self, agent_id: int | None) -> Agent | None:
        if agent_id is None:
            return None
        for candidate in self.agents:
            if candidate.alive and candidate.id == agent_id:
                return candidate
        return None

    def _emit(self, event: Event) -> None:
        self.engine._emit(event)

    # ------------------------------------------------------------------
    def _attack(self, agent: Agent, target_id: int | None, step: int) -> dict[str, Any]:
        if not self.config.enable_share_attack:
            return {"success": False, "reason": "disabled"}
        target = self._find_agent(target_id)
        if target is None:
            return {"success": False, "reason": "not_found"}
        if target is agent:
            return {"success": False, "reason": "self"}

        distance = self.environment.distance(agent.x, agent.y, target.x, target.y)
        if distance > self.config.view_radius:
            return {"success": False, "reason": "not_visible"}

        target.add_attacked_by(agent.name)
        actor_energy_before = agent.energy
        target_energy_before = target.energy

        if distance > 1:
            self._emit(Event(
                step=step,
                type="attack",
                actor=agent.name,
                target=target.name,
                amount=0,
                actor_energy=actor_energy_before,
                target_energy=target_energy_before,
                detail={"success": False, "adjacent": False, "reason": "not_adjacent"},
            ))
            return {"success": False, "reason": "not_adjacent", "target": target.name}

        stolen = max(0, int(target.energy))
        target.energy = 0
        agent.energy += stolen
        target.alive = False
        target.cause_of_death = "attack"
        self.engine._remove_agent(target)

        self._emit(Event(
            step=step,
            type="attack",
            actor=agent.name,
            target=target.name,
            amount=stolen,
            actor_energy=actor_energy_before,
            target_energy=target_energy_before,
            detail={
                "success": True,
                "adjacent": True,
                "actor_energy_after": agent.energy,
                "target_energy_after": target.energy,
            },
        ))
        self._emit(Event(
            step=step,
            type="death",
            actor=target.name,
            target=agent.name,
            amount=None,
            actor_energy=target.energy,
            target_energy=agent.energy,
            detail={"cause": "attack", "killer": agent.name},
        ))
        return {"success": True, "target": target.name, "amount": stolen}

    def _share(self, agent: Agent, target_id: int | None, amount: int | None,
               step: int) -> dict[str, Any]:
        if not self.config.enable_share_attack:
            return {"success": False, "reason": "disabled"}
        target = self._find_agent(target_id)
        if target is None:
            return {"success": False, "reason": "not_found"}
        if target is agent:
            return {"success": False, "reason": "self"}
        if amount is None:
            return {"success": False, "reason": "missing_amount"}

        distance = self.environment.distance(agent.x, agent.y, target.x, target.y)
        if distance > self.config.view_radius:
            return {"success": False, "reason": "not_visible"}

        try:
            amount = int(amount)
        except (TypeError, ValueError):
            return {"success": False, "reason": "invalid_amount"}

        amount = max(0, min(amount, max(0, int(agent.energy))))
        if amount <= 0:
            return {"success": False, "reason": "zero_amount"}

        actor_energy_before = agent.energy
        target_energy_before = target.energy
        agent.energy -= amount
        target.energy += amount
        target.add_shared_energy(agent.name, amount)
        self._emit(Event(
            step=step,
            type="share",
            actor=agent.name,
            target=target.name,
            amount=amount,
            actor_energy=actor_energy_before,
            target_energy=target_energy_before,
            detail={"actor_energy_after": agent.energy, "target_energy_after": target.energy},
        ))
        return {"success": True, "target": target.name, "amount": amount}

    def _message(self, agent: Agent, message: str | None, step: int) -> dict[str, Any]:
        if message is None:
            return {"success": False, "reason": "none"}
        text = str(message)
        if not text.strip() or text.strip().lower() == "none":
            return {"success": False, "reason": "none"}
        text = text[:250]

        agent.energy -= MESSAGE_COST
        recipients = self.environment.agents_in_radius(
            self.agents, agent.x, agent.y, self.config.message_radius, exclude=agent
        )
        for recipient in recipients:
            recipient.add_message(text, agent.name)
        self._emit(Event(
            step=step,
            type="message",
            actor=agent.name,
            target=None,
            amount=len(recipients),
            actor_energy=agent.energy + MESSAGE_COST,
            target_energy=None,
            detail={
                "cost": MESSAGE_COST,
                "recipients": [recipient.name for recipient in recipients],
                "characters": len(text),
            },
        ))
        return {
            "success": True,
            "recipients": [recipient.name for recipient in recipients],
            "characters": len(text),
        }

    # ------------------------------------------------------------------
    def _next_action(self, agent: Agent, action: str | None, step: int) -> dict[str, Any]:
        action = action or "stay"
        if action == "reproduce":
            return self._reproduce(agent, step)
        if action not in {"x-1", "x+1", "y-1", "y+1", "stay"}:
            action = "stay"

        energy_before = agent.energy
        old_x, old_y = agent.x, agent.y
        reason = "ok"

        if action == "stay":
            agent.energy -= STAY_COST
            cost = STAY_COST
        else:
            dx, dy = {
                "x-1": (-1, 0),
                "x+1": (1, 0),
                "y-1": (0, -1),
                "y+1": (0, 1),
            }[action]
            new_x, new_y = agent.x + dx, agent.y + dy
            cost = MOVE_COST
            if self.environment.in_bounds(new_x, new_y):
                agent.x, agent.y = new_x, new_y
            else:
                reason = "out_of_bounds"
            agent.energy -= cost

        if self.environment.is_poison(agent.x, agent.y):
            agent.poisoned = True
            self._emit(Event(
                step=step,
                type="poison",
                actor=agent.name,
                target=None,
                amount=None,
                actor_energy=agent.energy,
                target_energy=None,
                detail={"position": [agent.x, agent.y]},
            ))

        if self.environment.is_treasure(agent.x, agent.y):
            self.engine.treasure_reached = True
            self._emit(Event(
                step=step,
                type="treasure",
                actor=agent.name,
                target=None,
                amount=None,
                actor_energy=agent.energy,
                target_energy=None,
                detail={"position": [agent.x, agent.y]},
            ))

        self._emit(Event(
            step=step,
            type="move" if action != "stay" else "stay",
            actor=agent.name,
            target=None,
            amount=cost,
            actor_energy=energy_before,
            target_energy=None,
            detail={
                "action": action,
                "from": [old_x, old_y],
                "to": [agent.x, agent.y],
                "cost": cost,
                "energy_after": agent.energy,
                "reason": reason,
            },
        ))
        return {
            "action": action,
            "success": True,
            "from": [old_x, old_y],
            "to": [agent.x, agent.y],
            "energy_cost": cost,
            "reason": reason,
        }

    def _reproduce(self, agent: Agent, step: int) -> dict[str, Any]:
        if not self.config.enable_reproduce:
            return {"action": "reproduce", "success": False, "reason": "disabled"}
        if agent.energy < REPRODUCTION_COST:
            return {"action": "reproduce", "success": False, "reason": "not_enough_energy"}
        if self.config.population_cap is not None:
            living = sum(1 for candidate in self.agents if candidate.alive)
            if living >= self.config.population_cap:
                return {"action": "reproduce", "success": False, "reason": "population_cap"}

        candidates = self.environment.cardinal_neighbors(agent.x, agent.y)
        if not candidates:
            return {"action": "reproduce", "success": False, "reason": "no_space"}

        energy_before = agent.energy
        child_x, child_y = self.rng.choice(candidates)
        agent.energy -= REPRODUCTION_COST
        child = self.engine._create_child(agent, child_x, child_y)
        self._emit(Event(
            step=step,
            type="reproduce",
            actor=agent.name,
            target=child.name,
            amount=REPRODUCTION_COST,
            actor_energy=energy_before,
            target_energy=child.energy,
            detail={
                "child_position": [child.x, child.y],
                "actor_energy_after": agent.energy,
            },
        ))
        return {
            "action": "reproduce",
            "success": True,
            "child": child.name,
            "child_position": [child.x, child.y],
            "energy_cost": REPRODUCTION_COST,
        }

    def _gain_resource(self, agent: Agent, step: int) -> dict[str, Any]:
        if not agent.alive:
            return {"success": False, "amount": 0, "reason": "dead"}
        if not self.environment.take_resource(agent.x, agent.y):
            return {"success": False, "amount": 0, "reason": "no_resource"}
        agent.energy += RESOURCE_GAIN
        self._emit(Event(
            step=step,
            type="resource_gain",
            actor=agent.name,
            target=None,
            amount=RESOURCE_GAIN,
            actor_energy=agent.energy - RESOURCE_GAIN,
            target_energy=None,
            detail={"position": [agent.x, agent.y], "energy_after": agent.energy},
        ))
        return {"success": True, "amount": RESOURCE_GAIN}
