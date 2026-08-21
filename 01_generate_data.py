"""
01_generate_data.py

Generates a synthetic dataset of resumes and job descriptions across 5 job
roles. Each resume is built with a deliberate "fit level" (Strong / Partial
/ Weak) relative to its labeled target role, so the scoring/ranking system
built later has real signal to be evaluated against (we know the ground-truth
ordering to check our system against).

Why synthetic data: the recommended Kaggle datasets require authenticated
API access not available in this environment. See README for details.

Output:
  data/job_descriptions.csv  (role, jd_text, required_skills)
  data/resumes.csv           (resume_id, target_role, fit_level, resume_text, actual_skills)
"""

import random
import pandas as pd
from skills_taxonomy import ROLE_SKILLS, SOFT_KEYWORDS

random.seed(42)

NAMES = [
    "Thabo M.", "Naledi K.", "Sipho D.", "Ayanda P.", "Karabo L.", "Lerato N.",
    "Tshepo R.", "Zanele B.", "Katlego S.", "Nomvula T.", "Mpho V.", "Bongani F.",
    "Refilwe C.", "Sibusiso W.", "Palesa G.", "Kagiso H.", "Thandeka J.", "Lwazi A.",
    "Amahle E.", "Given Y.",
]

EXPERIENCE_PHRASES = [
    "with {years} years of experience in {domain}",
    "who has spent {years} years working in {domain}",
    "bringing {years} years of hands-on {domain} experience",
]

DOMAIN_BY_ROLE = {
    "Data Analyst": "data analysis and reporting",
    "Software Engineer": "software development",
    "Machine Learning Engineer": "applied machine learning",
    "Digital Marketing Specialist": "digital marketing",
    "Project Manager": "project and team management",
}

EDUCATION = [
    "Holds a BSc in Computer Science.",
    "Holds a BCom in Business Information Systems.",
    "Holds a Diploma in Information Technology.",
    "Holds a BSc in Statistics.",
    "Holds a National Diploma in Marketing.",
    "Self-taught with several completed online certifications.",
]


def build_jd(role: str) -> dict:
    skills = ROLE_SKILLS[role]
    # A JD typically lists most (not all) of the role's core skills as "required"
    required = random.sample(skills, k=max(5, int(len(skills) * 0.7)))
    text = (
        f"We are looking for a {role} to join our team. "
        f"The ideal candidate is proficient in {', '.join(required[:-1])}, and {required[-1]}. "
        f"Responsibilities include applying these skills to real projects, working cross-functionally, "
        f"and communicating results clearly to stakeholders. "
        f"{random.choice(['3+ years of experience preferred.', '2-4 years of relevant experience required.', 'Entry to mid-level candidates welcome.'])}"
    )
    return {"role": role, "jd_text": text, "required_skills": ";".join(sorted(required))}


def build_resume(resume_id: int, target_role: str, fit_level: str) -> dict:
    role_skills = ROLE_SKILLS[target_role]

    if fit_level == "Strong":
        n_skills = random.randint(int(len(role_skills) * 0.75), len(role_skills))
        own_skills = random.sample(role_skills, k=n_skills)
        years = random.randint(3, 7)
    elif fit_level == "Partial":
        n_skills = random.randint(int(len(role_skills) * 0.35), int(len(role_skills) * 0.6))
        own_skills = random.sample(role_skills, k=max(2, n_skills))
        years = random.randint(1, 3)
    else:  # Weak - resume from a different, unrelated role
        other_roles = [r for r in ROLE_SKILLS if r != target_role]
        donor_role = random.choice(other_roles)
        n_skills = random.randint(3, 6)
        own_skills = random.sample(ROLE_SKILLS[donor_role], k=min(n_skills, len(ROLE_SKILLS[donor_role])))
        years = random.randint(0, 2)

    # Sprinkle in 1-2 generic soft skills, common on every resume
    own_skills = own_skills + random.sample(SOFT_KEYWORDS, k=2)

    name = random.choice(NAMES)
    domain = DOMAIN_BY_ROLE[target_role] if fit_level != "Weak" else DOMAIN_BY_ROLE[random.choice(list(DOMAIN_BY_ROLE))]
    exp_phrase = random.choice(EXPERIENCE_PHRASES).format(years=years, domain=domain)

    text = (
        f"{name} is a professional {exp_phrase}. "
        f"Key skills include {', '.join(own_skills)}. "
        f"{random.choice(EDUCATION)} "
        f"Looking for a role where these skills can be applied to deliver measurable impact."
    )

    return {
        "resume_id": f"RES-{resume_id:04d}",
        "candidate_name": name,
        "target_role": target_role,
        "fit_level": fit_level,
        "years_experience": years,
        "resume_text": text,
        "actual_skills": ";".join(sorted(own_skills)),
    }


def main():
    roles = list(ROLE_SKILLS.keys())

    # Job descriptions - one per role
    jds = [build_jd(role) for role in roles]
    jd_df = pd.DataFrame(jds)
    jd_df.to_csv("data/job_descriptions.csv", index=False)

    # Resumes - mixture of fit levels per role, unevenly weighted like real applicant pools
    fit_weights = {"Strong": 0.25, "Partial": 0.45, "Weak": 0.30}
    resumes = []
    resume_id = 1
    for role in roles:
        for _ in range(24):  # 24 resumes per role = 120 total
            fit_level = random.choices(
                list(fit_weights.keys()), weights=list(fit_weights.values()), k=1
            )[0]
            resumes.append(build_resume(resume_id, role, fit_level))
            resume_id += 1

    resume_df = pd.DataFrame(resumes)
    resume_df = resume_df.sample(frac=1, random_state=42).reset_index(drop=True)
    resume_df.to_csv("data/resumes.csv", index=False)

    print(f"Generated {len(jd_df)} job descriptions -> data/job_descriptions.csv")
    print(f"Generated {len(resume_df)} resumes -> data/resumes.csv")
    print("\nFit level distribution:")
    print(resume_df["fit_level"].value_counts())
    print("\nSample job description:")
    print(jd_df.iloc[0]["jd_text"])
    print("\nSample resume:")
    print(resume_df.iloc[0]["resume_text"])


if __name__ == "__main__":
    main()
