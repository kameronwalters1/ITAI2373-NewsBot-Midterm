# Deployment Guide

## Local run (supported)
Use Python 3.10+, install `requirements.txt`, then run `streamlit run app.py`.

## Streamlit Community Cloud (optional)
Push the repository to a public GitHub repository, create a Streamlit deployment, choose `app.py` as the entry point, and use the pinned dependencies in `requirements.txt`. The project has no secrets requirement. Check the hosting provider's current resource, privacy, and sharing rules before publishing.

## Docker (future option)
A container image can be added using a Python slim base, install pinned requirements, copy source and sample data, expose Streamlit's port, and start with `streamlit run app.py --server.address=0.0.0.0`. Add health checks and non-root execution before production.

## Production readiness gaps
This course prototype has no authentication, database, live ingestion, translation engine, robust NER, request queue, monitoring, or formal security review. Do not deploy it for confidential data or make business-critical decisions from its outputs.
