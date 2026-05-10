from typing import Dict
from datetime import datetime
from dataclasses import dataclass, field

@dataclass
class OptimizationTrial:
    """Результат одной итерации оптимизации"""
    iteration: int
    params: Dict[str, float]
    score: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        return {
            'iteration': self.iteration,
            'params': self.params.copy(),
            'score': self.score,
            'timestamp': self.timestamp
        }