from enum import Enum


class Action(str, Enum):
    TRAIN = "train"
    PREDICT = "predict"
    RETRAIN = "retrain"


def decide(has_model: bool, data_changed: bool) -> Action:
    if not has_model:
        return Action.TRAIN
    if data_changed:
        return Action.RETRAIN
    return Action.PREDICT
