# AI Recommendation Logic (Tech Stack Recommender)

## Description
This project builds a simple content-based recommendation system for Project 3 of the DecodeLabs AI Internship. It takes a user's skills as input and recommends the top 3 most relevant career paths (like Data Scientist, DevOps Engineer, Backend Developer, etc.) using TF-IDF vectorization and Cosine Similarity to match user profiles with job role attributes.

## How to Run
1. Make sure Python is installed on your system.
2. Install the required library:
   ```
   pip install scikit-learn
   ```
3. Open a terminal in the project folder.
4. Run the following command:
   ```
   python recommender.py
   ```
5. Enter 3 of your skills or interests when prompted (e.g., Python, Cloud, Automation).
6. The script will display your top 3 recommended career paths along with their match scores.

## Features
- Takes minimum 3 user inputs (skills/interests)
- Uses TF-IDF to convert text into weighted numerical vectors
- Uses Cosine Similarity to measure alignment between user profile and job roles
- Follows a 4-step pipeline: Ingestion → Scoring → Sorting → Filtering
- Returns a ranked Top-3 list of recommendations

## Key Concepts
- Content-Based Filtering
- TF-IDF (Term Frequency-Inverse Document Frequency)
- Cosine Similarity
- Vector Mapping / Shared Vocabulary Space

## Author
Maham Fatima
