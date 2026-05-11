"""
Визуализация результатов экспериментов
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional


class ResultsVisualizer:
    """Визуализатор результатов оптимизации"""
    
    def __init__(self, output_dir: str = "figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Стилизация
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("Set2")
    
    def plot_learning_curves(self, histories: Dict[str, List[float]], 
                             n_initial: int = 10,
                             smooth_window: int = 5,
                             save: bool = True) -> plt.Figure:
        """
        Построение кривых обучения с доверительными интервалами
        
        Параметры:
            histories: словарь {алгоритм: список историй по повторениям}
            n_initial: сколько начальных случайных точек (для BO)
            smooth_window: окно сглаживания
        """
        colors = {
            'random_search': 'gray',
            'bayesian': 'blue',
            'genetic': 'green',
            'annealing': 'orange'
        }
        labels = {
            'random_search': 'Random Search',
            'bayesian': 'Bayesian Optimization',
            'genetic': 'Genetic Algorithm',
            'annealing': 'Simulated Annealing'
        }
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        for algo_name, hist_list in histories.items():
            # Преобразование в массив
            if isinstance(hist_list[0], list):
                # Множественные повторения
                hist_array = np.array(hist_list)
                mean_hist = np.mean(hist_array, axis=0)
                std_hist = np.std(hist_array, axis=0)
                
                # Сглаживание
                if smooth_window > 1:
                    mean_hist = np.convolve(mean_hist, 
                                            np.ones(smooth_window)/smooth_window, 
                                            mode='valid')
                    std_hist = std_hist[smooth_window-1:]
                    x = np.arange(len(mean_hist))
                else:
                    x = np.arange(len(mean_hist))
                
                ax.plot(x, mean_hist, color=colors[algo_name], 
                       label=labels[algo_name], linewidth=2)
                ax.fill_between(x, mean_hist - std_hist, mean_hist + std_hist,
                               color=colors[algo_name], alpha=0.2)
            else:
                # Одно повторение
                ax.plot(hist_list, color=colors[algo_name], 
                       label=labels[algo_name], linewidth=2)
        
        ax.set_xlabel('Итерация', fontsize=12)
        ax.set_ylabel('NDCG@10', fontsize=12)
        ax.set_title('Сходимость алгоритмов оптимизации\n'
                    '(затенение — ±1σ по 5 запускам)', fontsize=14)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.6, 0.9)
        
        if save:
            plt.savefig(self.output_dir / 'learning_curves.png', dpi=150, 
                       bbox_inches='tight')
        
        return fig
    
    def plot_boxplot(self, results_df: pd.DataFrame, 
                     save: bool = True) -> plt.Figure:
        """
        Построение boxplot итоговых результатов
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Подготовка данных
        data = []
        labels = []
        
        optimizer_order = ['random_search', 'bayesian', 'genetic', 'annealing']
        optimizer_labels = ['Random Search', 'Bayesian\nOptimization', 
                           'Genetic\nAlgorithm', 'Simulated\nAnnealing']
        
        for opt in optimizer_order:
            opt_data = results_df[results_df['optimizer'] == opt]['best_score'].values
            data.append(opt_data)
            labels.append(optimizer_labels[optimizer_order.index(opt)])
        
        bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.6)
        
        colors = ['gray', 'blue', 'green', 'orange']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_ylabel('NDCG@10 (после 100 итераций)', fontsize=12)
        ax.set_title('Распределение итогового качества оптимизации\n'
                    '(5 запусков на алгоритм)', fontsize=14)
        ax.grid(axis='y', alpha=0.3)
        
        # Добавление медианных значений
        medians = [np.median(d) for d in data]
        for i, median in enumerate(medians, 1):
            ax.text(i, median + 0.003, f'{median:.3f}', 
                   ha='center', va='bottom', fontsize=9)
        
        if save:
            plt.savefig(self.output_dir / 'boxplot.png', dpi=150, 
                       bbox_inches='tight')
        
        return fig
    
    def plot_pareto_front(self, results_df: pd.DataFrame,
                          save: bool = True) -> plt.Figure:
        """
        Построение Pareto фронта (качество vs время)
        """
        fig, ax = plt.subplots(figsize=(10, 7))
        
        colors = {
            'random_search': 'gray',
            'bayesian': 'blue',
            'genetic': 'green',
            'annealing': 'orange'
        }
        markers = {
            'random_search': 'x',
            'bayesian': 'o',
            'genetic': 's',
            'annealing': '^'
        }
        labels = {
            'random_search': 'Random Search',
            'bayesian': 'Bayesian Optimization',
            'genetic': 'Genetic Algorithm',
            'annealing': 'Simulated Annealing'
        }
        
        for opt in results_df['optimizer'].unique():
            opt_data = results_df[results_df['optimizer'] == opt]
            times = opt_data['time_seconds'].values
            scores = opt_data['best_score'].values
            
            ax.scatter(times, scores, c=colors[opt], marker=markers[opt],
                      label=labels[opt], alpha=0.7, s=80)
        
        # Построение Pareto фронта (максимизация)
        all_points = results_df[['time_seconds', 'best_score']].values
        # Сортировка по времени
        sorted_points = all_points[all_points[:, 0].argsort()]
        
        pareto_points = []
        current_max = -np.inf
        for point in sorted_points:
            if point[1] > current_max:
                pareto_points.append(point)
                current_max = point[1]
        
        pareto_points = np.array(pareto_points)
        ax.plot(pareto_points[:, 0], pareto_points[:, 1], 'k--', linewidth=2,
               label='Pareto frontier')
        
        ax.set_xlabel('Время эксперимента (секунды)', fontsize=12)
        ax.set_ylabel('NDCG@10 (итоговый)', fontsize=12)
        ax.set_title('Компромисс качество-время для алгоритмов оптимизации', fontsize=14)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        
        if save:
            plt.savefig(self.output_dir / 'pareto_front.png', dpi=150,
                       bbox_inches='tight')
        
        return fig
    
    def plot_heatmap(self, param_scores: Dict[tuple, float],
                    param_names: List[str],
                    save: bool = True) -> plt.Figure:
        """
        Построение тепловой карты зависимости качества от параметров
        """
        if len(param_names) != 2:
            print("Heatmap requires exactly 2 parameters")
            return None
        
        # Преобразование в матрицу
        param1_vals = sorted(set([p[0] for p in param_scores.keys()]))
        param2_vals = sorted(set([p[1] for p in param_scores.keys()]))
        
        matrix = np.zeros((len(param2_vals), len(param1_vals)))
        for (p1, p2), score in param_scores.items():
            i = param1_vals.index(p1)
            j = param2_vals.index(p2)
            matrix[j, i] = score
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(matrix, cmap='viridis', aspect='auto',
                       extent=[min(param1_vals), max(param1_vals),
                               min(param2_vals), max(param2_vals)],
                       origin='lower')
        
        ax.set_xlabel(param_names[0], fontsize=12)
        ax.set_ylabel(param_names[1], fontsize=12)
        ax.set_title(f'Зависимость NDCG@10 от {param_names[0]} и {param_names[1]}', 
                    fontsize=14)
        
        plt.colorbar(im, ax=ax, label='NDCG@10')
        
        if save:
            plt.savefig(self.output_dir / 'heatmap.png', dpi=150,
                       bbox_inches='tight')
        
        return fig
    
    def plot_all(self, histories: Dict[str, List[float]], 
                results_df: pd.DataFrame,
                param_scores: Optional[Dict[tuple, float]] = None,
                save: bool = True):
        """
        Построение всех графиков
        """
        self.plot_learning_curves(histories, save=save)
        self.plot_boxplot(results_df, save=save)
        self.plot_pareto_front(results_df, save=save)
        
        if param_scores:
            self.plot_heatmap(param_scores, ['α', 'k'], save=save)
        
        print(f"All figures saved to {self.output_dir}")