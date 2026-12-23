# The agent's container. It holds the chart image and nothing else: no grader,
# no task data and no reference answer. Grading runs in a separate container
# built from tests/Dockerfile, which receives /app/answer.txt.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

WORKDIR /app
COPY {image_name} /app/{image_name}
