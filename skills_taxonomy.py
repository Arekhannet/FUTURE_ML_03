"""
skills_taxonomy.py

A shared skills taxonomy used both to generate synthetic resumes/job
descriptions and to extract skills from text later in the pipeline.
Organised by role so we can build resumes with realistic, role-coherent
skill sets rather than random keyword soup.
"""

ROLE_SKILLS = {
    "Data Analyst": [
        "sql", "excel", "python", "power bi", "tableau", "data visualization",
        "statistics", "pandas", "numpy", "a/b testing", "data cleaning",
        "dashboarding", "google sheets", "r", "etl",
    ],
    "Software Engineer": [
        "python", "java", "javascript", "git", "rest api", "sql",
        "object oriented programming", "docker", "unit testing", "algorithms",
        "data structures", "ci/cd", "linux", "system design", "aws",
    ],
    "Machine Learning Engineer": [
        "python", "machine learning", "deep learning", "tensorflow", "pytorch",
        "scikit-learn", "nlp", "computer vision", "sql", "data preprocessing",
        "model deployment", "docker", "mlops", "statistics", "feature engineering",
    ],
    "Digital Marketing Specialist": [
        "seo", "google analytics", "content marketing", "social media marketing",
        "email marketing", "google ads", "copywriting", "ppc", "canva",
        "hubspot", "campaign management", "a/b testing", "brand strategy",
    ],
    "Project Manager": [
        "agile", "scrum", "jira", "stakeholder management", "risk management",
        "budgeting", "gantt charts", "communication", "leadership",
        "kanban", "ms project", "resource planning", "confluence",
    ],
}

# Flat set of every known skill, used for extraction/matching.
ALL_SKILLS = sorted({skill for skills in ROLE_SKILLS.values() for skill in skills})

# A handful of general "soft" keywords that show up across many resumes but
# aren't role-differentiating skills on their own (used to add noise/realism).
SOFT_KEYWORDS = [
    "teamwork", "problem solving", "time management", "communication",
    "adaptability", "critical thinking", "collaboration",
]
