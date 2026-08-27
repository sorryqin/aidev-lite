from ....models import Decision, DecisionFunction, DefaultState


class ModelNode:
    def __init__(self, decide: DecisionFunction) -> None:
        self.decide = decide

    def invoke(self, state: DefaultState) -> Decision:
        return self.decide(state)
