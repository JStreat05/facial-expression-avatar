"""Frame smoothing: majority vote over the last N frames plus a confidence threshold."""
from collections import Counter, deque


class ExpressionSmoother:
    def __init__(self, window: int = 5, min_confidence: float = 0.5, initial: str = "neutral"):
        self.history: deque[str] = deque(maxlen=window)
        self.min_confidence = min_confidence
        self.current = initial

    def update(self, label: str, confidence: float) -> str:
        """Add one frame's prediction and return the expression the avatar should show."""
        if confidence >= self.min_confidence:
            self.history.append(label)
        if self.history:
            winner, count = Counter(self.history).most_common(1)[0]
            if count > len(self.history) / 2:
                self.current = winner
        return self.current

    def reset(self):
        self.history.clear()
