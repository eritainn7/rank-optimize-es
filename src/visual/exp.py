# Код для построения (пример)
import matplotlib.pyplot as plt
import numpy as np

# Данные (пример - замените на реальные результаты)
iterations = np.arange(1, 101)

# Синтетические данные для демонстрации (в реальной работе будут ваши)
rs = 0.65 + 0.15 * (1 - np.exp(-iterations / 30)) + np.random.normal(0, 0.01, 100)
bo = 0.65 + 0.20 * (1 - np.exp(-iterations / 15)) + np.random.normal(0, 0.005, 100)
ga = 0.65 + 0.18 * (1 - np.exp(-iterations / 25)) + np.random.normal(0, 0.008, 100)
sa = 0.65 + 0.12 * (1 - np.exp(-iterations / 40)) + np.random.normal(0, 0.012, 100)

optimal = 0.87

plt.figure(figsize=(12, 7))

plt.plot(iterations, rs, label='Random Search', color='gray', linewidth=1.5)
plt.plot(iterations, bo, label='Bayesian Optimization', color='blue', linewidth=2)
plt.plot(iterations, ga, label='Genetic Algorithm', color='green', linewidth=2)
plt.plot(iterations, sa, label='Simulated Annealing', color='orange', linewidth=2)
plt.axhline(y=optimal, color='red', linestyle='--', label='Optimal (Grid Search)', linewidth=1.5)

plt.fill_between(iterations, bo - 0.01, bo + 0.01, alpha=0.2, color='blue')
plt.fill_between(iterations, ga - 0.015, ga + 0.015, alpha=0.2, color='green')
plt.fill_between(iterations, sa - 0.02, sa + 0.02, alpha=0.2, color='orange')

plt.xlabel('Номер итерации', fontsize=12)
plt.ylabel('NDCG@10', fontsize=12)
plt.title('Сходимость алгоритмов оптимизации параметров гибридного поиска\n(усреднено по 5 запускам, затенение — ±1σ)', fontsize=14)
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.ylim(0.6, 0.9)

plt.tight_layout()
plt.savefig('figures/learning_curves.png', dpi=150)
plt.show()