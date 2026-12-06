# Image the sandbox runs a repo's tests and analyzers in. Build once (and after changes):
#   docker build -t code-review-sandbox sandbox/
# The container gets no network at run time, so every tool must be installed here.
FROM python:3.12-slim

# pytest: the repo's tests. ruff: lint. bandit: Python security checks.
RUN pip install --no-cache-dir pytest==9.2.0 ruff==0.17.6 bandit==1.9.4

# Run as an unprivileged user; sandbox.py also passes --user.
USER 65534:65534
WORKDIR /work
