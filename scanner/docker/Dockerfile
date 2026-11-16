# syntax=docker/dockerfile:1@sha256:4edf897a3ffa55b89f906fc8cc78afdb3f1834cc9c7083565e611a8a7d5fe99e
FROM python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1

FROM base AS tools
COPY scanner/docker/fetch_tools.py /build/fetch_tools.py
COPY --from=inputs /tools /build-inputs/tools
RUN --network=none python /build/fetch_tools.py

FROM base AS dependencies
COPY scanner/docker/check_wheels.py /build/check_wheels.py
COPY scanner/requirements.lock /build/requirements.lock
COPY scanner/requirements-semgrep.lock /build/requirements-semgrep.lock
COPY --from=inputs /api /build-inputs/api
COPY --from=inputs /semgrep /build-inputs/semgrep
RUN --network=none python /build/check_wheels.py /build/requirements.lock /build-inputs/api/requirements-linux.lock \
    && python -m venv /opt/api && /opt/api/bin/pip install --no-cache-dir --no-index \
    --find-links=/build-inputs/api --require-hashes -r /build-inputs/api/requirements-linux.lock
RUN --network=none python /build/check_wheels.py /build/requirements-semgrep.lock /build-inputs/semgrep/requirements-linux.lock \
    && python -m venv /opt/semgrep && /opt/semgrep/bin/pip install --no-cache-dir --no-index \
    --find-links=/build-inputs/semgrep --require-hashes -r /build-inputs/semgrep/requirements-linux.lock

FROM base AS runtime
COPY --from=tools /tools/ /
RUN ldconfig
COPY --from=dependencies /opt/api /opt/api
COPY --from=dependencies /opt/semgrep /opt/semgrep
ENV PATH=/opt/api/bin:/usr/local/bin:/usr/bin:/bin \
    CVD_CERTS_DIR=/usr/local/etc/certs \
    SEMGREP_BIN=/opt/semgrep/bin/semgrep GITLEAKS_BIN=/usr/local/bin/gitleaks \
    SEMGREP_VERSION_BIN=/opt/semgrep/lib/python3.11/site-packages/semgrep/bin/semgrep-core \
    OSV_SCANNER_BIN=/usr/local/bin/osv-scanner CLAMSCAN_BIN=/usr/local/bin/clamscan \
    CLAMAV_DATABASE_DIR=/data/clamav OSV_DATABASE_DIR=/data/osv \
    JOBS_ROOT=/data/jobs TMPDIR=/tmp HOME=/tmp MOBSF_URL=http://mobsf:8000
WORKDIR /app
COPY contracts/__init__.py contracts/models.py /app/contracts/
COPY scanner/*.py /app/scanner/
COPY scanner/adapters /app/scanner/adapters
COPY scanner/rules /app/scanner/rules
COPY scanner/tool-versions.json /app/scanner/tool-versions.json
RUN mkdir -p /data/jobs /data/osv /data/clamav /run/clamav \
    && chown 10001:10001 /run/clamav && chmod -R a=rX /app
USER 10001:10001
EXPOSE 8012
CMD ["python", "-m", "scanner.deployment"]

FROM runtime AS test
COPY scanner/tests /app/scanner/tests
COPY scanner/contract /app/scanner/contract
COPY scanner/examples /app/scanner/examples
COPY scanner/docker/*.py /app/scanner/docker/
CMD ["python", "-m", "pytest", "scanner/tests", "-q", "-k", "not live", "-p", "no:cacheprovider"]

FROM runtime AS production
