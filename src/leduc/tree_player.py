from .model_spec import bot_raise_to
from .players import Player
from .tree.artifacts import load_artifact
from .tree.fast import FastModel
from .tree.features import build_features


def sizing_target(view, classes, probabilities, representatives):
    # Choose the pot fraction first, then consider a shove within that bucket.
    totals = {}
    chances = dict(zip(classes, probabilities))
    for label, probability in chances.items():
        bucket = label.split("|")[0]
        totals[bucket] = totals.get(bucket, 0) + probability
    bucket = max(totals, key=totals.get)
    normal = bucket + "|false"
    shove = bucket + "|true"
    prefer_all_in = chances.get(shove, 0) > chances.get(normal, 0)
    ratio = representatives.get(normal, representatives.get(shove))
    if ratio is None:
        raise ValueError(f"Missing declared size representative: {bucket}")
    return bot_raise_to(view, ratio, prefer_all_in)


class TreePlayer(Player):
    def __init__(self, nickname, artifact_path=None, player_count=2, payload=None):
        super().__init__(nickname)
        if player_count != 2:
            raise ValueError("TreePlayer currently supports heads-up games only")
        self.artifact = payload if payload is not None else load_artifact(artifact_path)
        self.features = self.artifact["features"]
        self.action_model = FastModel(self.artifact["action_model"], self.features,
                                      self.artifact["action_alpha"])
        sizing = self.artifact["sizing_model"]
        self.sizing_model = FastModel(sizing, self.features,
                                      self.artifact.get("sizing_alpha", 0)) if sizing else None

    def choose_action(self, view):
        row = build_features(view)
        probabilities = self.action_model.probabilities(row)
        action = self.action_model.classes[probabilities.argmax()]
        if action == "continue":
            return {"action": "check_call"}
        if action == "fold":
            if "fold" in view["legal_actions"]:
                return {"action": "fold"}
            return {"action": "check_call"}
        if "raise" not in view["legal_actions"]:
            return {"action": "check_call"}
        classes = self.artifact["sizing_classes"]
        if self.sizing_model is not None:
            classes = self.sizing_model.classes
            probabilities = self.sizing_model.probabilities(row)
        elif classes:
            probabilities = [1.0]
        else:
            return {"action": "check_call"}
        target = sizing_target(view, classes, probabilities, self.artifact["sizing_representatives"])
        return {"action": "raise", "target": target}
