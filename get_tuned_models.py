import os

from google import genai


PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "iris-mlops-500315")
LOCATION = "us-central1"

client = genai.Client(
    vertexai=True,
    project=PROJECT_ID,
    location=LOCATION,
)


print("Tuning jobs:")
print("-" * 80)

for job in client.tunings.list():
    print(f"Name: {job.name}")
    print(f"State: {job.state}")
    print(f"Display name: {getattr(job, 'display_name', None)}")

    if job.tuned_model:
        print(f"Model: {job.tuned_model.model}")
        print(f"Endpoint: {job.tuned_model.endpoint}")

    print("-" * 80)

