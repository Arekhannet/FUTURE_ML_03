"""
04_visualize.py

Generates charts to communicate scoring/ranking results to a non-technical
audience (recruiter / HR manager):

  1. Score distribution by fit level (box plot) - validates scoring logic
  2. Top 10 candidate ranking for one example role (horizontal bar chart)
  3. Average skill match % by fit level (bar chart)
  4. Skill gap frequency - most commonly missing skills across all candidates
  5. Role-by-role average candidate quality (bar chart)

Output: charts/*.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

sns.set_theme(style="whitegrid")
FIT_ORDER = ["Weak", "Partial", "Strong"]


def plot_score_distribution(df, filename):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=df, x="fit_level", y="final_score", order=FIT_ORDER,
                palette=["#d64545", "#e8a33d", "#4a9e5c"], ax=ax)
    ax.set_title("Final Score Distribution by Known Fit Level")
    ax.set_xlabel("Fit Level")
    ax.set_ylabel("Final Score")
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150)
    plt.close()


def plot_top_candidates(rankings, role, filename):
    top = rankings[rankings["jd_role"] == role].sort_values("final_score", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#4a9e5c" if f == "Strong" else "#e8a33d" if f == "Partial" else "#d64545" for f in top["fit_level"]]
    ax.barh(top["candidate_name"][::-1], top["final_score"][::-1], color=colors[::-1])
    ax.set_xlabel("Final Score")
    ax.set_title(f"Top 10 Ranked Candidates - {role}")
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150)
    plt.close()


def plot_avg_skill_match(df, filename):
    avg = df.groupby("fit_level")["skill_match_pct"].mean().reindex(FIT_ORDER)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(avg.index, avg.values, color=["#d64545", "#e8a33d", "#4a9e5c"])
    ax.set_ylabel("Average Skill Match %")
    ax.set_title("Average Skill Match % by Fit Level")
    for i, v in enumerate(avg.values):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center")
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150)
    plt.close()


def plot_skill_gap_frequency(skill_gaps_df, filename, top_n=10):
    all_missing = []
    for s in skill_gaps_df["missing_skills"].dropna():
        if s:
            all_missing.extend(s.split(";"))
    counts = Counter(all_missing).most_common(top_n)
    if not counts:
        return
    skills, freqs = zip(*counts)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(list(skills)[::-1], list(freqs)[::-1], color="#3d6bb3")
    ax.set_xlabel("Number of Candidates Missing This Skill")
    ax.set_title("Most Common Skill Gaps (across all candidates)")
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150)
    plt.close()


def plot_role_quality(df, filename):
    avg = df.groupby("target_role")["final_score"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(avg.index, avg.values, color="#3d6bb3")
    ax.set_ylabel("Average Final Score")
    ax.set_title("Average Candidate Quality by Role (applicant pool)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(f"charts/{filename}", dpi=150)
    plt.close()


def main():
    rankings = pd.read_csv("data/rankings.csv")
    skill_gaps = pd.read_csv("data/skill_gaps.csv")

    same_role = rankings[rankings["target_role"] == rankings["jd_role"]]

    plot_score_distribution(same_role, "score_distribution_by_fit_level.png")
    plot_top_candidates(rankings, "Data Analyst", "top10_candidates_data_analyst.png")
    plot_avg_skill_match(same_role, "avg_skill_match_by_fit_level.png")
    plot_skill_gap_frequency(skill_gaps, "top_skill_gaps.png")
    plot_role_quality(same_role, "avg_candidate_quality_by_role.png")

    print("Saved 5 charts to ./charts")


if __name__ == "__main__":
    main()
