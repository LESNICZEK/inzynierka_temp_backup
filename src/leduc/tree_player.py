from .players import Player
from .tree.artifacts import load_artifact
from .tree.features import build_features
from .tree.train import frame, smoothed_proba


class TreePlayer(Player):
    def __init__(self, nickname, artifact_path=None, player_count=2, payload=None):
        super().__init__(nickname)
        if player_count != 2:
            raise ValueError("TreePlayer currently supports heads-up games only")
        self.artifact = payload if payload is not None else load_artifact(artifact_path)
        self.features = self.artifact["features"]

    def choose_action(self, view):
        row = build_features(view)
        model = self.artifact["action_model"]
        probabilities = smoothed_proba(model, [row], self.features,
                                       self.artifact["action_alpha"])[0]
        action = model.named_steps["tree"].classes_[probabilities.argmax()]
        if action == "continue":
            return {"action": "check_call"}
        if action == "fold":
            if "fold" in view["legal_actions"]:
                return {"action": "fold"}
            return {"action": "check_call"}
        if "raise" not in view["legal_actions"]:
            return {"action": "check_call"}
        sizing = self.artifact["sizing_model"]
        if sizing is not None:
            probabilities = smoothed_proba(sizing, [row], self.features)[0]
            outcome = sizing.named_steps["tree"].classes_[probabilities.argmax()]
        else:
            outcomes = self.artifact["sizing_classes"]
            if not outcomes:
                return {"action": "check_call"}
            outcome = outcomes[0]
        bucket, all_in = outcome.rsplit("|", 1)
        if all_in == "true":
            target = view["max_raise_to"]
        else:
            representatives = self.artifact["sizing_representatives"]
            if outcome not in representatives:
                raise ValueError(f"Missing declared size representative: {outcome}")
            ratio = representatives[outcome]
            target = view["current_bet"] + round(view["pot"] * ratio)
        target = max(view["min_raise_to"], min(view["max_raise_to"], target))
        return {"action": "raise", "target": target}
