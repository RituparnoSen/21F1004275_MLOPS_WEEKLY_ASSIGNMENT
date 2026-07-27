# Week 6 - Continuous Deployment of IRIS ML API

## Overview
This project demonstrates a complete Continuous Deployment (CD) pipeline for the IRIS Machine Learning API using Docker, GitHub Actions, Google Artifact Registry, and Google Kubernetes Engine (GKE).

## Features
- Flask-based IRIS prediction REST API
- Dockerized application
- Docker image stored in Google Artifact Registry
- Application deployed on Google Kubernetes Engine (GKE)
- Automated Continuous Deployment using GitHub Actions
- Secure authentication using Google Workload Identity Federation (OIDC)

## Tech Stack
- Python
- Flask
- Docker
- Kubernetes (GKE)
- Google Artifact Registry
- GitHub Actions
- Google Cloud Platform

## Project Structure
├── app.py
├── Dockerfile
├── requirements.txt
├── artifacts/
├── .github/
│ └── workflows/
│ ├── ci.yml
│ └── cd.yml
└── README.md


## Deployment Workflow

1. Push code to the `week_6` branch.
2. GitHub Actions authenticates with Google Cloud using Workload Identity Federation.
3. Docker image is built automatically.
4. Image is pushed to Google Artifact Registry.
5. GitHub Actions connects to the GKE cluster.
6. Kubernetes updates the deployment with the latest Docker image.

## API Endpoint

### Health Check


GET /


Response


IRIS Prediction API is running!


### Prediction


POST /predict


Example Request

```json
{
  "features": [5.1, 3.5, 1.4, 0.2]
}

Example Response

{
  "prediction": 0
}
