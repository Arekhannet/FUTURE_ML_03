"""
02_preprocess_extract_skills.py

- Cleans resume and job description text (lowercasing, punctuation removal,
  stopword removal via NLTK).
- Extracts skills from both resumes and job descriptions using spaCy's
  PhraseMatcher against our skills taxonomy. This is genuine NLP-based
  extraction (not just re-reading the `actual_skills` column we generated) -
  it works directly off the free-text `resume_text` / `jd_text`, the same
  way it would on a real, unlabelled resume.

Output:
  data/resumes_processed.csv          (adds clean_text, extracted_skills)
  data/job_descriptions_processed.csv (adds clean_text, extracted_skills)
"""

import re
import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher
import nltk
from nltk.corpus import stopwords

from skills_taxonomy import ALL_SKILLS

nltk.download("stopwords", quiet=True)
STOPWORDS = set(stopwords.words("english"))

nlp = spacy.load("en_core_web_sm")

# Build a PhraseMatcher over the skills taxonomy so multi-word skills like
# "machine learning" or "power bi" are matched as single units, not lost
# to naive word-splitting.
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
skill_patterns = [nlp.make_doc(skill) for skill in ALL_SKILLS]
matcher.add("SKILLS", skill_patterns)


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


def extract_skills(raw_text: str) -> str:
    """Runs spaCy's PhraseMatcher on the raw (uncleaned) text so multi-word
    skill phrases with their original spacing are matched correctly."""
    doc = nlp(raw_text.lower())
    matches = matcher(doc)
    found = {doc[start:end].text for _, start, end in matches}
    return ";".join(sorted(found))


def process_file(path: str, text_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["clean_text"] = df[text_col].apply(clean_text)
    df["extracted_skills"] = df[text_col].apply(extract_skills)
    return df


def main():
    resumes = process_file("data/resumes.csv", "resume_text")
    resumes.to_csv("data/resumes_processed.csv", index=False)

    jds = process_file("data/job_descriptions.csv", "jd_text")
    jds.to_csv("data/job_descriptions_processed.csv", index=False)

    print(f"Processed {len(resumes)} resumes -> data/resumes_processed.csv")
    print(f"Processed {len(jds)} job descriptions -> data/job_descriptions_processed.csv")

    print("\nExample skill extraction (resume):")
    row = resumes.iloc[0]
    print(f"Text: {row['resume_text']}")
    print(f"Extracted skills: {row['extracted_skills']}")

    print("\nExample skill extraction (job description):")
    row = jds.iloc[0]
    print(f"Role: {row['role']}")
    print(f"Extracted skills: {row['extracted_skills']}")


if __name__ == "__main__":
    main()
