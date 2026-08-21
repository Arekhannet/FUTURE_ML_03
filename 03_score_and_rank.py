"""
03_score_and_rank.py

Core scoring logic. For each role's job description, every resume gets:

  1. A TF-IDF cosine similarity score against the JD text (captures overall
     semantic/textual relevance, not just exact skill keywords).
  2. A skill-overlap score: (skills resume has AND JD requires) / (skills
     JD requires) - a transparent, explainable % skill match.
  3. A blended final score (60% skill match, 40% text similarity) used for
     ranking, weighted toward skill match since that's what's most directly
     explainable to a recruiter.
  4. A skill gap list: required skills the candidate is missing.

Candidates are ranked per role, and we evaluate ranking quality against the
known ground-truth fit_level labels (Strong should rank above Partial should
rank above Weak) using Spearman correlation as a sanity check on scoring
logic - not a claim of a "real" accuracy metric, since fit_level itself was
a generation parameter, not ground truth for real resumes.

Output:
  data/rankings.csv               (all resume x role scores, ranked)
  data/skill_gaps.csv             (per-candidate missing skills, for target role)
  models/scoring_summary.json
"""

import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import spearmanr

FIT_ORDER = {"Strong": 3, "Partial": 2, "Weak": 1}


def skill_match_score(resume_skills: set, required_skills: set) -> float:
    if not required_skills:
        return 0.0
    return len(resume_skills & required_skills) / len(required_skills)


def main():
    resumes = pd.read_csv("data/resumes_processed.csv")
    jds = pd.read_csv("data/job_descriptions_processed.csv")

    resumes["extracted_skills"] = resumes["extracted_skills"].fillna("")
    jds["extracted_skills"] = jds["extracted_skills"].fillna("")

    # Fit one shared TF-IDF space across all resumes + all JDs so cosine
    # similarity is meaningful between the two.
    all_text = pd.concat([resumes["clean_text"], jds["clean_text"]], ignore_index=True)
    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=1)
    vectorizer.fit(all_text)

    resume_vecs = vectorizer.transform(resumes["clean_text"])
    jd_vecs = vectorizer.transform(jds["clean_text"])

    all_rows = []
    for jd_idx, jd_row in jds.iterrows():
        role = jd_row["role"]
        required_skills = set(jd_row["extracted_skills"].split(";")) if jd_row["extracted_skills"] else set()
        jd_vec = jd_vecs[jd_idx]

        sims = cosine_similarity(jd_vec, resume_vecs).flatten()

        for i, resume_row in resumes.iterrows():
            resume_skills = set(resume_row["extracted_skills"].split(";")) if resume_row["extracted_skills"] else set()
            skill_score = skill_match_score(resume_skills, required_skills)
            text_score = sims[i]
            final_score = 0.6 * skill_score + 0.4 * text_score
            missing_skills = sorted(required_skills - resume_skills)

            all_rows.append({
                "resume_id": resume_row["resume_id"],
                "candidate_name": resume_row["candidate_name"],
                "target_role": resume_row["target_role"],
                "fit_level": resume_row["fit_level"],
                "jd_role": role,
                "skill_match_pct": round(skill_score * 100, 1),
                "text_similarity": round(float(text_score), 4),
                "final_score": round(final_score, 4),
                "missing_skills": ";".join(missing_skills),
            })

    rankings = pd.DataFrame(all_rows)

    # Rank candidates within each JD role by final_score (descending)
    rankings["rank_within_role"] = (
        rankings.groupby("jd_role")["final_score"].rank(ascending=False, method="min").astype(int)
    )
    rankings = rankings.sort_values(["jd_role", "rank_within_role"]).reset_index(drop=True)
    rankings.to_csv("data/rankings.csv", index=False)

    # --- Sanity-check the scoring logic against known fit_level, restricted
    # to same-role comparisons only (target_role == jd_role) ---
    same_role = rankings[rankings["target_role"] == rankings["jd_role"]].copy()
    same_role["fit_rank_truth"] = same_role["fit_level"].map(FIT_ORDER)
    corr, pval = spearmanr(same_role["final_score"], same_role["fit_rank_truth"])

    # --- Skill gap report: for each candidate, against their OWN target role ---
    skill_gaps = same_role[[
        "resume_id", "candidate_name", "target_role", "fit_level",
        "skill_match_pct", "final_score", "missing_skills",
    ]].sort_values(["target_role", "final_score"], ascending=[True, False])
    skill_gaps.to_csv("data/skill_gaps.csv", index=False)

    summary = {
        "n_resumes": len(resumes),
        "n_roles": len(jds),
        "spearman_corr_score_vs_fit_level": round(float(corr), 4),
        "spearman_pvalue": round(float(pval), 6),
        "avg_skill_match_by_fit_level": same_role.groupby("fit_level")["skill_match_pct"].mean().round(1).to_dict(),
    }
    with open("models/scoring_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Scoring complete.")
    print(f"\nSpearman correlation (final_score vs known fit_level): {corr:.3f} (p={pval:.4f})")
    print("\nAverage skill match % by fit level (sanity check - should increase Strong > Partial > Weak):")
    print(same_role.groupby("fit_level")["skill_match_pct"].mean().round(1))

    print("\nTop 5 candidates for 'Data Analyst':")
    top5 = rankings[rankings["jd_role"] == "Data Analyst"].head(5)
    print(top5[["candidate_name", "fit_level", "skill_match_pct", "final_score", "rank_within_role"]].to_string(index=False))

    print("\nSaved: data/rankings.csv, data/skill_gaps.csv, models/scoring_summary.json")


if __name__ == "__main__":
    main()
