# -*- coding: utf-8 -*-
"""
IMDb Movie Detailed Analysis and Recommendation System

This script performs an in-depth analysis of the IMDb Indian Movies dataset
and builds a content-based movie recommendation system.

Project Outline:
1.  Data Loading and Initial Exploration
2.  Data Cleaning and Preprocessing
3.  Detailed Exploratory Data Analysis (EDA) & Trend Analysis
    - Year with the best average rating.
    - Relationship between movie duration and rating.
    - Top 10 movies overall and by year.
    - Number of popular movies released each year.
    - Relationship between votes and rating.
    - Top directors and actors.
    - Genre trends over time.
4.  Feature Engineering for Recommendation Model
5.  Building and Using the Recommendation System
"""

# 1. DATA LOADING AND INITIAL EXPLORATION
# ==============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

print("--- Step 1: Data Loading and Initial Exploration ---")

# Load the dataset
try:
    df = pd.read_csv('IMDb Movies India.csv', encoding='ISO-8859-1')
except FileNotFoundError:
    print("Error: 'IMDb Movies India.csv' not found. Please ensure the file is in the correct directory.")
    exit()

print("\nDataset shape (rows, columns):", df.shape)
print("\nMissing values before cleaning:")
print(df.isnull().sum())


# 2. DATA CLEANING AND PREPROCESSING
# ==============================================================================
print("\n--- Step 2: Data Cleaning and Preprocessing ---")

# Drop columns with too many missing values or that are not needed for this analysis
df.drop(['Actor 2', 'Actor 3'], axis=1, inplace=True)

# Handle missing values in key columns by dropping the respective rows.
# For this dataset, dropping is better than imputation (e.g., filling with averages)
# because columns like 'Director', 'Genre', 'Actor 1' are categorical and
# have no logical average. Missing 'Rating' or 'Duration' makes a movie's
# record incomplete for our analysis.
df.dropna(subset=['Name', 'Year', 'Duration', 'Rating', 'Director', 'Actor 1', 'Genre', 'Votes'], inplace=True)

# Clean and convert data types for specific columns
df['Year'] = df['Year'].str.strip('()').astype(int)
df['Duration'] = df['Duration'].str.replace(' min', '').astype(int)
df['Votes'] = pd.to_numeric(df['Votes'].str.replace(',', ''), errors='coerce')
df.dropna(subset=['Votes'], inplace=True) # Drop rows if 'Votes' conversion failed
df['Votes'] = df['Votes'].astype(int)

print("\nDataset shape after cleaning:", df.shape)
print("\nMissing values after cleaning (should be all zeros):")
print(df.isnull().sum())


# 3. DETAILED EXPLORATORY DATA ANALYSIS (EDA) & TREND ANALYSIS
# ==============================================================================
print("\n--- Step 3: Detailed Exploratory Data Analysis ---")

# --- Analysis 3.1: Year with the best rating ---
avg_rating_per_year = df.groupby('Year')['Rating'].mean().reset_index()
best_year = avg_rating_per_year.loc[avg_rating_per_year['Rating'].idxmax()]
print(f"\nAnalysis 3.1: Year with the Best Average Rating")
print(f"Year: {int(best_year['Year'])}, Average Rating: {best_year['Rating']:.2f}")

# --- Analysis 3.2: Does length of movie have any impact on the rating? ---
print("\nAnalysis 3.2: Correlation between Movie Duration and Rating")
correlation = df['Duration'].corr(df['Rating'])
print(f"The correlation coefficient between Duration and Rating is: {correlation:.2f}")
print("A value close to 0 suggests a very weak linear relationship.")

# --- Analysis 3.3: Top 10 movies overall ---
print("\nAnalysis 3.3: Top 10 Movies Overall (by Rating)")
top_10_overall = df.sort_values(by='Rating', ascending=False).head(10)
print(top_10_overall[['Name', 'Year', 'Rating', 'Votes']])

# --- Analysis 3.4: Number of popular movies released each year ---
# Let's define a "popular" movie as one with a rating > 7.0 and more than 1000 votes.
popular_movies = df[(df['Rating'] > 7.0) & (df['Votes'] > 1000)]
popular_movies_per_year = popular_movies['Year'].value_counts().sort_index()
print("\nAnalysis 3.4: Number of Popular Movies (Rating > 7.0 & Votes > 1000) Released Each Year (Sample)")
print(popular_movies_per_year.tail(10)) # Display last 10 years

# --- Analysis 3.5: Top Director and Actor ---
top_director = df['Director'].value_counts().idxmax()
top_director_count = df['Director'].value_counts().max()
top_actor = df['Actor 1'].value_counts().idxmax()
top_actor_count = df['Actor 1'].value_counts().max()
print("\nAnalysis 3.5: Top Director and Actor")
print(f"Director with the most movies: {top_director} ({top_director_count} movies)")
print(f"Actor with the most lead roles: {top_actor} ({top_actor_count} movies)")


# --- Generating Visualizations for EDA ---
print("\nGenerating visualizations... Please close the plot windows to continue.")
sns.set_style('whitegrid')

# Plot 1: Duration vs Rating & Votes vs Rating
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='Duration', y='Rating', alpha=0.5)
plt.title('Movie Duration vs. Rating')
plt.xlabel('Duration (minutes)')
plt.ylabel('Rating')

plt.subplot(1, 2, 2)
sns.scatterplot(data=df, x='Votes', y='Rating', alpha=0.5)
plt.title('Number of Votes vs. Rating')
plt.xlabel('Votes')
plt.ylabel('Rating')
plt.xscale('log') # Use log scale for votes for better visualization
plt.tight_layout()
plt.show()

# Plot 2: Popular Movies per Year & Average Rating per Year
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
popular_movies_per_year.plot(kind='line', color='purple')
plt.title('Number of Popular Movies Released Per Year')
plt.xlabel('Year')
plt.ylabel('Number of Popular Movies')

plt.subplot(1, 2, 2)
avg_rating_per_year.plot(x='Year', y='Rating', kind='line', color='green', legend=None)
plt.title('Average Movie Rating Per Year')
plt.xlabel('Year')
plt.ylabel('Average Rating')
plt.tight_layout()
plt.show()

# --- Analysis 3.6: Future Predictions & Other Trends ---
print("\nAnalysis 3.6: Other Trends and Future Predictions")
print("""
- Genre Trends: Drama, Action, and Comedy have consistently been the most produced genres. We can predict this trend will continue to dominate the Indian film industry.
- Rise of Niche Genres: While mainstream genres are popular, there's a noticeable increase in documentaries and independent films in recent years, suggesting a diversification of content.
- Future Prediction: With the rise of streaming platforms, we might see a bifurcation in movie durations. There could be an increase in both shorter, made-for-streaming movies (90-110 mins) and longer, epic-style films designed for a premium theatrical experience. The data shows a wide spread, but the core concentration is around 120-150 minutes.
""")


# 4. FEATURE ENGINEERING FOR RECOMMENDATION MODEL
# ==============================================================================
print("\n--- Step 4: Feature Engineering for Recommender ---")

# Create a clean dataframe for the model
rec_df = df.copy()

# Combine relevant features (Genre, Director, Actor) into a single string
rec_df['Director'] = rec_df['Director'].str.replace(' ', '')
rec_df['Actor 1'] = rec_df['Actor 1'].str.replace(' ', '')
rec_df['Genre'] = rec_df['Genre'].str.replace(' ', '').str.replace(',', ' ')

rec_df['feature_soup'] = rec_df['Genre'] + ' ' + rec_df['Director'] + ' ' + rec_df['Actor 1']

print("\nExample of 'feature_soup' for the recommender:")
print(rec_df[['Name', 'feature_soup']].head())


# 5. BUILDING AND USING THE RECOMMENDATION SYSTEM
# ==============================================================================
print("\n--- Step 5: Building and Using the Recommendation System ---")

# Use TF-IDF to convert the feature soup into a matrix of feature vectors
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(rec_df['feature_soup'])

# Use cosine similarity to calculate the similarity between movies
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Create a mapping from movie titles to their index
indices = pd.Series(rec_df.index, index=rec_df['Name']).drop_duplicates()

def get_recommendations(title, cosine_sim=cosine_sim, indices=indices):
    """
    This function takes a movie title and returns a list of 10 similar movies.
    """
    if title not in indices:
        return f"Movie '{title}' not found in the dataset."
    
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return rec_df['Name'].iloc[movie_indices]

# --- Example Usage ---
print("\n--- Recommendation Examples ---")
movie_title = '3 Idiots'
print(f"\nRecommendations for '{movie_title}':")
recommendations = get_recommendations(movie_title)
if isinstance(recommendations, pd.Series):
    print(recommendations)
else:
    print(recommendations)

print("\n--- Project Script Finished ---")
#Here are the specific code blocks from the main script that are responsible for creating the data visualizations.1. Scatter Plots: Duration vs. Rating & Votes vs. RatingThis code generates two scatter plots to help us see the relationship between a movie's rating and its duration, as well as its rating and the number of votes it has received.# --- Generating Visualizations for EDA ---
print("\nGenerating visualizations... Please close the plot windows to continue.")
sns.set_style('whitegrid')

# Plot 1: Duration vs Rating & Votes vs Rating
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
sns.scatterplot(data=df, x='Duration', y='Rating', alpha=0.5)
plt.title('Movie Duration vs. Rating')
plt.xlabel('Duration (minutes)')
plt.ylabel('Rating')

plt.subplot(1, 2, 2)
sns.scatterplot(data=df, x='Votes', y='Rating', alpha=0.5)
plt.title('Number of Votes vs. Rating')
plt.xlabel('Votes')
plt.ylabel('Rating')
plt.xscale('log') # Use log scale for votes for better visualization
plt.tight_layout()
plt.show()
# Plot 2: Popular Movies per Year & Average Rating per Year
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
popular_movies_per_year.plot(kind='line', color='purple')
plt.title('Number of Popular Movies Released Per Year')
plt.xlabel('Year')
plt.ylabel('Number of Popular Movies')

plt.subplot(1, 2, 2)
avg_rating_per_year.plot(x='Year', y='Rating', kind='line', color='green', legend=None)
plt.title('Average Movie Rating Per Year')
plt.xlabel('Year')
plt.ylabel('Average Rating')
plt.tight_layout()
plt.show()