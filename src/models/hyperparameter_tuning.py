"""
NutriVision - Hyperparameter Tuning Scaffold

Proporciona una interfaz ligera para ejecutar búsquedas de hiperparámetros
sobre el entrenamiento de modelos YOLO usando Ultralytics. Este archivo
es un scaffold: en un entorno real se integraría con un sistema de
experimentos (MLflow, Weights&Biases) y con almacenamiento de checkpoints.
"""

from typing import Dict, Any, List
import itertools
import logging

logger = logging.getLogger(__name__)


class HyperparameterTuner:
    def __init__(self, base_config: Dict[str, Any]):
        self.base_config = base_config
        self.results = []

    def _grid_from_space(self, param_grid: Dict[str, List[Any]]):
        keys = list(param_grid.keys())
        for values in itertools.product(*(param_grid[k] for k in keys)):
            yield dict(zip(keys, values))

    def run_grid_search(self, param_grid: Dict[str, List[Any]], train_fn):
        """
        Ejecuta una búsqueda en grid.

        Args:
            param_grid: Diccionario con listas de valores por parámetro
            train_fn: Función que acepta un config dict y devuelve métricas
        Returns:
            Lista de resultados con config y métricas
        """
        for cfg in self._grid_from_space(param_grid):
            config = self.base_config.copy()
            config.update(cfg)
            logger.info(f"🔎 Entrenando con config: {cfg}")
            try:
                metrics = train_fn(config)
                self.results.append({'config': config, 'metrics': metrics})
                logger.info(f"✅ Resultado: {metrics}")
            except Exception as e:
                logger.error(f"❌ Error entrenando con {cfg}: {e}")
                self.results.append({'config': config, 'metrics': None, 'error': str(e)})
        return self.results


if __name__ == '__main__':
    # Ejemplo de uso (mock)
    def mock_train(cfg):
        # Simula métricas devueltas por un entrenamiento
        return {'mAP@0.5': 0.5 + 0.01 * (cfg.get('lr', 0.01) * 100)}

    tuner = HyperparameterTuner(base_config={'epochs': 10})
    grid = {'lr': [0.01, 0.001], 'batch_size': [8, 16]}
    results = tuner.run_grid_search(grid, mock_train)
    print(results)
