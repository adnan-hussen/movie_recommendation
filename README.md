# Movie Recommendation System

A machine learning project that implements two recommendation approaches: collaborative filtering using Singular Value Decomposition (SVD) and content-based filtering with TF-IDF cosine similarity on movie genres.

## Overview

This system analyzes user-movie rating patterns from the MovieLens Latest Small dataset to predict unseen movies and generate personalized recommendations. The collaborative filtering model trains on historical ratings to estimate user preferences, while the content-based approach identifies similar movies based on genre features.

## Features

- **Collaborative Filtering**: SVD-based model trained on user ratings with RMSE evaluation and Precision/Recall@10 metrics
- **Content-Based Filtering**: Genre similarity recommendations using TF-IDF vectorization and cosine similarity
- **Metrics**: RMSE, Precision@10, and Recall@10 evaluation against test data

## Dataset

MovieLens Latest Small: 100K+ ratings across 9K+ movies from 600+ users.

## Dependencies

- scikit-surprise
- pandas
- numpy
- scikit-learn
