# AI Resume Screening & Ranking System

An NLP system that reads resume text, extracts skills, compares each resume
against a job description, and produces a ranked, explainable shortlist of
candidates — including exactly which required skills each candidate is
missing. Built for the kind of screening workflow used by HR-tech
platforms and internal recruitment teams to cut manual resume reading time.

## Project structure

```
resume_screening_project/
├── data/
│   ├── resumes.csv                     # Raw generated resumes
│   ├── job_descriptions.csv            # Raw generated JDs
│   ├── resumes_processed.csv           # + clean_text, extracted_skills
│   ├── job_descriptions_processed.csv  # + clean_text, extracted_skills
│   ├── rankings.csv                    # Every resume scored against every JD
│   └── skill_gaps.csv                  # Per-candidate missing skills (own target role)
├── models/
│   └── scoring_summary.json
├── charts/
├── skills_taxonomy.py       # Shared skills list used for generation + extraction
├── 01_generate_data.py
├── 02_preprocess_extract_skills.py
├── 03_score_and_rank.py
└── 04_visualize.py
```

## Pipeline

**1. Data.** 120 synthetic resumes across 5 roles (Data Analyst, Software
Engineer, Machine Learning Engineer, Digital Marketing Specialist, Project
Manager), each generated with a known **fit level** — Strong / Partial /
Weak — relative to its target role. This gives the scoring system a
verifiable ground truth to be checked against, the same way you'd validate
a real screening tool before trusting its output.

> Note: the recommended Kaggle datasets require authenticated API access
> not available in this build environment, so a synthetic dataset was used
> instead. The pipeline works unchanged on real resume/JD text — swap the
> input files in step 1/2.

**2. Preprocessing & skill extraction** (`02_preprocess_extract_skills.py`):
text is cleaned (lowercasing, punctuation/stopword removal), then skills are
extracted from the **raw free text** using spaCy's `PhraseMatcher` against a
shared skills taxonomy (`skills_taxonomy.py`) covering 5 role-specific skill
sets. Multi-word skills ("machine learning", "power bi") are matched as
single units, not lost to naive word splitting.

**3. Scoring & ranking** (`03_score_and_rank.py`): each resume is scored
against each job description with a blended, explainable formula:

```
final_score = 0.6 x skill_match_pct + 0.4 x tfidf_cosine_similarity
```

- **Skill match %** — the share of the JD's required skills the candidate
  actually has, extracted from their resume text (directly explainable:
  "you matched 8 of 10 required skills").
- **TF-IDF cosine similarity** — captures overall textual/semantic
  relevance beyond exact keyword overlap.

Skill match is weighted higher since it's the most transparent signal for a
recruiter to trust and audit.

**4. Skill gap identification**: for every candidate, `required_skills -
resume_skills` is computed and saved per-candidate — the exact list of
what's missing for their target role.

## Results

Scored against the known fit levels (as a sanity check on the scoring logic,
not a claim about a real labelled test set):

| Metric | Value |
|---|---|
| Resumes scored | 120 |
| Roles | 5 |
| Spearman correlation (final score vs. known fit level) | **0.923** (p < 0.001) |
| Avg. skill match % — Strong fit | 86.2% |
| Avg. skill match % — Partial fit | 48.0% |
| Avg. skill match % — Weak fit | 2.0% |

The strong, clean separation between fit levels (see
`score_distribution_by_fit_level.png`) shows the scoring logic reliably
ranks genuinely well-matched candidates above weakly-matched ones — the
core requirement for a usable screening tool.

## How this helps a hiring team

- **Ranked shortlist**: recruiters get candidates pre-ordered by role fit
  instead of reading every resume from scratch.
- **Explainable scores**: every score breaks down into "X% of required
  skills matched" plus a textual relevance score — never a black-box number.
- **Skill gap reports**: for borderline candidates, a recruiter can see
  exactly which skills are missing — useful for interview questions or
  identifying strong candidates who just need a specific skill confirmed.
- **Role-level insight**: `avg_candidate_quality_by_role.png` shows which
  open roles have a strong applicant pool vs. which need wider sourcing.

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk spacy scipy joblib
python -m spacy download en_core_web_sm
python 01_generate_data.py
python 02_preprocess_extract_skills.py
python 03_score_and_rank.py
python 04_visualize.py
```
