"""Visualization utilities for Q-value analysis."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_q_value_distribution(
    q_values_success: list[float],
    q_values_failure: list[float],
    save_path: str = None,
    title: str = "Q-Value Distribution",
):
    """Plot Q-value distributions for success vs failure actions.

    Reproduces Figure 4(b) from the paper.

    Args:
        q_values_success: Q-values for actions in successful trajectories.
        q_values_failure: Q-values for actions in failed trajectories.
        save_path: Path to save the figure.
        title: Plot title.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(q_values_success, bins=30, alpha=0.6, label="Success", color="#2ecc71", density=True)
    ax.hist(q_values_failure, bins=30, alpha=0.6, label="Failure", color="#e74c3c", density=True)

    ax.set_xlabel("Q-Value", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved Q-value distribution to {save_path}")
    plt.close()


def plot_preference_accuracy(
    train_acc: float,
    ind_test_acc: float,
    ood_test_acc: float,
    save_path: str = None,
):
    """Plot preference accuracy across train/IND test/OOD test sets.

    Reproduces Figure 4(a) from the paper.
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    sets = ["Train", "IND Test", "OOD Test"]
    accs = [train_acc, ind_test_acc, ood_test_acc]
    colors = ["#3498db", "#2ecc71", "#e74c3c"]

    bars = ax.bar(sets, accs, color=colors, width=0.5)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f'{acc:.1%}', ha='center', va='bottom', fontsize=11)

    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Preference Accuracy of Q-Value Model", fontsize=14)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_training_data_ablation(
    data_sizes: list[int],
    rewards: list[float],
    save_path: str = None,
):
    """Plot performance vs training data size.

    Reproduces Figure 5(a) from the paper.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(data_sizes, rewards, 'o-', color="#3498db", linewidth=2, markersize=8)
    ax.fill_between(data_sizes, rewards, alpha=0.1, color="#3498db")

    ax.set_xlabel("Number of Training Samples", fontsize=12)
    ax.set_ylabel("Average Reward", fontsize=12)
    ax.set_title("Effect of Training Data Size", fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_candidate_actions_ablation(
    n_values: list[int],
    step_level_rewards: list[float],
    traj_level_rewards: list[float],
    save_path: str = None,
):
    """Plot performance vs number of candidate actions.

    Reproduces Table 3 from the paper.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(n_values, step_level_rewards, 'o-', color="#2ecc71", linewidth=2,
            markersize=8, label="Step-level DPO")
    ax.plot(n_values, traj_level_rewards, 's--', color="#e74c3c", linewidth=2,
            markersize=8, label="Trajectory-level DPO")

    ax.set_xlabel("Number of Candidate Actions (n)", fontsize=12)
    ax.set_ylabel("Average Reward", fontsize=12)
    ax.set_title("Step-level vs Trajectory-level DPO", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
