# TextureBloom.

*Look closer. Feel the difference.*

**Designed & developed by Asma Manzoor**

## Overview

TextureBloom is an interactive multimedia retrieval and comparison tool that explores the visual similarities between textures, surfaces, and patterns. Users can upload their own images, browse an existing texture collection, or discover randomly selected textures through an editorial-inspired interface.

### Live Website

https://texturebloom-598033311742.us-east1.run.app

## Features

- Image-based texture similarity search
- Interactive collection browsing
- Random texture discovery through Surprise Me
- Ranked search results
- Adjustable number of results
- Cosine similarity and Euclidean distance comparison
- Custom minimalist website design

## Dataset

The deployed application contains 80 procedurally generated texture images across 10 categories, including woven, pleated, marbled, knitted, striped, and geometric patterns.

## Technical Approach

TextureBloom uses Local Binary Patterns (LBP) to extract visual texture features. Images are converted to grayscale and represented using normalized feature histograms. These feature representations are stored and compared against the query image to retrieve visually similar textures.

Two similarity measures are implemented:

- **Cosine Similarity:** Measures the similarity in feature vector direction.
- **Euclidean Distance:** Measures the numerical distance between feature vectors.

Users can compare both methods to explore differences in retrieval rankings.

## Technologies Used

- Python
- Streamlit
- NumPy
- Pillow
- Scikit-image
- Docker
- GitHub
- Google Cloud Run
- Google Cloud Build

## Running Locally

Install the required dependencies:

`python3 -m pip install -r requirements.txt`

Start the application:

`python3 -m streamlit run app.py`

## Deployment

TextureBloom is deployed using Google Cloud Run, with automated builds and deployments through GitHub and Google Cloud Build.

## Limitations

The system analyzes visual texture patterns rather than recognizing objects. Results are generally more meaningful when users upload close-up photographs of surfaces.

## Developer

Asma Manzoor

Computer Science — Brooklyn College

Multimedia Databases | Fall 2026
