from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# INGESTION: Job roles dataset (the "items")
# Each job role has a set of associated skills.
# -----------------------------
job_roles = {
    "Data Scientist": "Python SQL Machine Learning Data Analysis Statistics Pandas",
    "DevOps Engineer": "AWS Docker Kubernetes CI CD Automation Cloud Linux",
    "Backend Developer": "Java Python SQL APIs Databases Django Node",
    "Frontend Developer": "HTML CSS JavaScript React UI UX Design",
    "Cloud Architect": "AWS Azure Cloud Computing Networking Security Automation",
    "Machine Learning Engineer": "Python Machine Learning TensorFlow Neural Networks Deep Learning",
    "Cybersecurity Analyst": "Network Security Penetration Testing Firewalls Python Linux",
    "Mobile App Developer": "Kotlin Swift Flutter Mobile UI Java",
}

job_names = list(job_roles.keys())
job_texts = list(job_roles.values())

# -----------------------------
# INGESTION: Get user input (minimum 3 skills)
# -----------------------------
print("Enter 3 of your skills or interests (one at a time).")
skill1 = input("Skill 1: ")
skill2 = input("Skill 2: ")
skill3 = input("Skill 3: ")

user_profile = f"{skill1} {skill2} {skill3}"

# -----------------------------
# PROCESS: Vector Mapping using TF-IDF
# We combine job texts + user profile so they share the same vocabulary space.
# -----------------------------
all_texts = job_texts + [user_profile]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(all_texts)

# Last row is the user's vector, all rows before it are job vectors
job_vectors = tfidf_matrix[:-1]
user_vector = tfidf_matrix[-1]

# -----------------------------
# SCORING: Cosine Similarity between user profile and each job role
# -----------------------------
similarity_scores = cosine_similarity(user_vector, job_vectors)[0]

# -----------------------------
# SORTING: Rank job roles by similarity score (highest first)
# -----------------------------
ranked_jobs = sorted(
    zip(job_names, similarity_scores),
    key=lambda item: item[1],
    reverse=True
)

# -----------------------------
# FILTERING: Show only Top 3 recommendations
# -----------------------------
print("\nBased on your skills, here are your top 3 recommended career paths:\n")

top_n = 3
count = 0
for job, score in ranked_jobs:
    if score > 0:
        count += 1
        print(f"{count}. {job}  (match score: {round(score, 2)})")
    if count == top_n:
        break

if count == 0:
    print("No matching roles found. Try different or more common skill keywords.")