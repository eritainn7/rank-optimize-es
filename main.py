"""
Главный модуль для запуска экспериментов
"""
import argparse
import logging
import numpy as np
from pathlib import Path

from experiments import ExperimentRunner
from visualization import ResultsVisualizer
from config import PARAM_BOUNDS_FULL

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Elasticsearch Optimization Experiments')
    parser.add_argument('--dataset', type=str, default='nfcorpus',
                       help='Dataset name (nfcorpus, trec-covid, synthetic)')
    parser.add_argument('--search-mode', type=str, default='hybrid',
                       choices=['hybrid', 'linear'],
                       help='Hybrid search mode')
    parser.add_argument('--n-repeats', type=int, default=5,
                       help='Number of experiment repeats')
    parser.add_argument('--n-iterations', type=int, default=100,
                       help='Number of optimization iterations')
    parser.add_argument('--force-reindex', action='store_true',
                       help='Force reindexing')
    parser.add_argument('--skip-setup', action='store_true',
                       help='Skip setup (use existing index)')
    
    args = parser.parse_args()
    
    logger.info("=== Elasticsearch Optimization Experiments ===")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Search mode: {args.search_mode}")
    logger.info(f"Repeats: {args.n_repeats}, Iterations: {args.n_iterations}")
    
    # Запуск экспериментов
    runner = ExperimentRunner()
    
    if not args.skip_setup:
        logger.info("Setting up experiment environment...")
        success = runner.setup(
            dataset_name=args.dataset,
            force_reindex=args.force_reindex
        )
        if not success:
            logger.error("Setup failed. Exiting.")
            return
    
    # Запуск экспериментов
    logger.info("Running experiments...")
    results_df = runner.run_full_experiments(
        n_repeats=args.n_repeats,
        search_mode=args.search_mode,
        n_iterations=args.n_iterations
    )
    
    # Подготовка историй для визуализации
    histories = {}
    for opt in ['random_search', 'bayesian', 'genetic', 'annealing']:
        opt_histories = []
        for repeat in range(args.n_repeats):
            mask = (results_df['optimizer'] == opt) & (results_df['repeat'] == repeat)
            if mask.any():
                history = results_df[mask].iloc[0]['history']
                # Дополнение истории до одинаковой длины
                if len(history) < args.n_iterations:
                    history = history + [history[-1]] * (args.n_iterations - len(history))
                opt_histories.append(history)
        if opt_histories:
            histories[opt] = opt_histories
    
    # Визуализация
    logger.info("Generating visualizations...")
    visualizer = ResultsVisualizer()
    visualizer.plot_all(histories, results_df, param_scores=None)
    
    # Вывод сводной статистики
    logger.info("\n=== Summary Statistics ===")
    summary = results_df.groupby('optimizer')['best_score'].agg(['mean', 'std', 'max'])
    logger.info(f"\n{summary}")
    
    # Вывод лучших параметров
    logger.info("\n=== Best Parameters Found ===")
    for opt in ['random_search', 'bayesian', 'genetic', 'annealing']:
        best_row = results_df[results_df['optimizer'] == opt].loc[
            results_df[results_df['optimizer'] == opt]['best_score'].idxmax()
        ]
        logger.info(f"{opt.upper()}: {best_row['best_params']} -> NDCG@10 = {best_row['best_score']:.4f}")
    
    # Очистка
    runner.cleanup()
    
    logger.info("Experiments completed successfully!")


if __name__ == "__main__":
    main()