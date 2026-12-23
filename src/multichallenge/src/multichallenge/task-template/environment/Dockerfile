# The agent's container. It holds the conversation and nothing else: no grader,
# no criterion and no reference reply. Grading runs in a separate container
# built from tests/Dockerfile, which receives only /app/reply.txt.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

WORKDIR /app
COPY conversation.json /app/conversation.json
